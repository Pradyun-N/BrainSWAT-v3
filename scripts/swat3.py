"""BRAIN SWAT v3: the clinician-facing tool, as its own application.

    python scripts/swat3.py                      # starts on http://127.0.0.1:8790/

A SEPARATE app from scripts/explore.py, which is left exactly as it is, on its own port.

It is the Brain SWAT viewer with the v3 layer on top, so NOTHING of the viewer is lost: the two
hemispheres as their own 3D models on black, the area outlines and names, the network view, the real
bridge fibres with their strength, the time play, the AI plan, the spread risk, the therapy race and
the function chart. On top of that, from the v3 mock-up:

  * the disease CATEGORY in the header -- A detect, then strengthen (Alzheimer's, Parkinson's, ALS),
    B restore the connection (stroke, TBI, tumour, MS) -- and the tab bar shows only that category;
  * the four steps as tabs along the bottom: identify, evaluate, predict and simulate, recommend;
  * "Suggest a plan", which runs the real search in src/brain_model/suggest.py and can be put
    straight into the viewer's own plan controls.

Simulated tissue repair is off, so the output is function KEPT, never healing.
Serves on this laptop only (127.0.0.1). Keep this window open; press Ctrl+C to stop.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_model import diseases  # noqa: E402
from brain_model.care_service import CareService  # noqa: E402
from brain_model.patient import deep_merge  # noqa: E402
from brain_model.planning import mode_label, variant, with_targets  # noqa: E402
from brain_model.suggest import category_of, search_plan  # noqa: E402
from brain_model.utils import load_config  # noqa: E402
from brain_model.visualization.swat3_view import swat3_page, with_swat3  # noqa: E402

LOCK = threading.Lock()          # one simulation at a time: they are CPU-bound
SEARCH_LOCK = threading.Lock()   # one plan search at a time, WITHOUT holding up the rest of the page
WAITING = threading.Event()      # set while somebody at the page is waiting: the warm-up stands back
JOBS: dict = {}                  # the suggestion searches, which take minutes
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 2))
UPLOADS = ROOT / "results" / "uploads"
DEFAULTS = {"A": "alzheimers", "B": "stroke"}


class Swat3Service(CareService):
    """The viewer's service, which can also run a plan found by "Suggest a plan" exactly as found."""

    def plans(self, cfg: dict, prediction: dict | None, judge: dict | None = None):
        if not (judge or {}).get("suggested"):
            return super().plans(cfg, prediction, judge)
        out = super().plans(cfg, prediction, None)
        mode = judge["mode"]
        plan = with_targets(variant(cfg, therapy={"mode": mode}), judge.get("targets") or [])
        out.insert(1, ("suggested", f"Suggested plan: {mode_label(mode)}", plan))
        return out


def patient_args(request: dict) -> dict:
    """The patient part of a request: a clicked area, a preset, or an uploaded patient."""
    return {"area": request.get("area"), "severity": float(request.get("severity", 0.9)),
            "disorder": request.get("disorder", "stroke"), "preset": request.get("preset") or None,
            "overrides": request.get("overrides") or None, "patient": request.get("patient")}


def timed(name: str, fn):
    t0 = time.time()
    WAITING.set()
    with LOCK:
        WAITING.clear()
        out = fn()
    print(f"{name} [{time.time() - t0:.1f} s]", flush=True)
    return 200, out


def handle_predict(service: CareService, request: dict) -> tuple[int, dict]:
    area = str(request.get("area", ""))
    if not area.startswith(("L_", "R_")):
        return 400, {"error": "area must be a full name like L_6d"}
    with LOCK:
        out = service.predict(area, float(request.get("severity", 0.9)), request.get("disorder", "stroke"))
    return 200, out


def handle_simulate(service: CareService, request: dict) -> tuple[int, dict]:
    """One patient, every plan: the same call the viewer makes, plus the v3 meta."""
    t0 = time.time()
    kw = dict(**patient_args(request), start_day=request.get("start_day"),
              judge=request.get("judge"), prediction=request.get("prediction"))
    if service.cached(**kw):
        payload = service.simulate(**kw)
    else:
        WAITING.set()               # the warm-up waits for its next turn instead of blocking this
        with LOCK:
            WAITING.clear()
            payload = service.simulate(**kw)
    care = payload["meta"]["care"]
    print(f"simulate {care['patient'].get('epicentre')}: " +
          ", ".join(f"{c['label'].split(':')[0]} keeps {c['measures']['final_function'] * 100:.1f}%"
                    for c in payload["conditions"].values()) +
          f"  [{time.time() - t0:.1f} s]", flush=True)
    return 200, with_swat3(payload)


def handle_intake(service: CareService, request: dict) -> tuple[int, dict]:
    kind = request.get("kind")
    data = dict(request)
    if kind == "mask":
        import base64
        import re
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(request.get("filename", "mask.nii.gz")))[-80:]
        if not name.endswith((".nii", ".nii.gz")):
            return 400, {"error": "the lesion mask must be a .nii or .nii.gz file"}
        UPLOADS.mkdir(parents=True, exist_ok=True)
        path = UPLOADS / name
        path.write_bytes(base64.b64decode(request.get("data_b64", "")))
        data = {"path": str(path), "disorder": request.get("disorder", "stroke")}
    with LOCK:
        out = service.intake(kind, data)
    return 200, out


def handle_reference(request: dict) -> tuple[int, dict]:
    """Where a patient sits among REAL people: the reference bands from scripts/build_reference.py.

    With no patient data it returns the cohorts themselves (how many people, the typical left-right
    correlation, the band's middle line per area), which is what the page draws behind the patient.
    Given `profile` (180 twin values) or `scan` (a path under external/), it lays that patient over.
    """
    import numpy as np

    from brain_model.reference import compare, load_band, twin_profile
    folder = ROOT / "results" / "reference"
    if not (folder / "healthy.npz").exists():
        return 200, {"ready": False,
                     "note": "no reference bands yet: run python scripts/build_reference.py"}
    healthy = load_band(folder / "healthy.npz")
    disease = str((request.get("patient") or {}).get("disorder") or request.get("disorder") or "stroke")
    name = "stroke" if category_of(disease) == "B" else "alz"
    cohort = load_band(folder / f"{name}.npz") if (folder / f"{name}.npz").exists() else None
    out = {"ready": True, "cohort": name, "disease": disease,
           "healthy_people": healthy["n_people"],
           "healthy_mean_twin_r": float(np.tanh(np.nanmean(healthy["mean"]))),
           "healthy_median_per_area": [None if not np.isfinite(v) else float(v)
                                       for v in np.tanh(healthy["p50"])],
           "healthy_low_per_area": [None if not np.isfinite(v) else float(v)
                                    for v in np.tanh(healthy["p10"])]}
    if cohort is not None and len(cohort["mean"]) == len(healthy["mean"]):
        out["patient_people"] = cohort["n_people"]
        out["patient_mean_twin_r"] = float(np.tanh(np.nanmean(cohort["mean"])))
        out["patient_median_per_area"] = [None if not np.isfinite(v) else float(v)
                                          for v in np.tanh(cohort["p50"])]
    elif cohort is not None:
        # category A's cohort is resting EEG, so its measures are not the 180 area pairs
        out["patient_people"] = cohort["n_people"]
        out["patient_note"] = (f"{cohort['n_people']} people measured from resting EEG "
                               f"({cohort['areas']} measures each), not from the 180 area pairs")
    profile = request.get("profile")
    scan = request.get("scan")
    if profile is None and scan:
        path = (ROOT / str(scan)).resolve()
        if not str(path).startswith(str((ROOT / "external").resolve())) or not path.exists():
            return 400, {"error": "the scan must be a file inside external/"}
        with np.load(path, allow_pickle=True) as d:
            if "ts" not in d.files:
                return 400, {"error": "that file holds no area signals (`ts`)"}
            profile = twin_profile(d["ts"]).tolist()
    if profile is not None:
        p = np.array([np.nan if v is None else float(v) for v in profile], float)
        vs_h = compare(p, healthy, healthy)
        out["patient"] = {
            "mean_twin_r": vs_h["mean_twin_r"],
            "follows_a_healthy_brain": vs_h["correlation_with_cohort"],
            "areas_below_healthy_band": vs_h["areas_below_healthy_band"],
            "extent_percent": vs_h["extent_percent"],
            "wellness_percentile": vs_h["wellness_percentile"],
            "areas_compared": vs_h["areas_compared"],
            "twin_r_per_area": [None if not np.isfinite(v) else float(v) for v in np.tanh(p)]}
        if cohort is not None and len(cohort["mean"]) == len(p):
            out["patient"]["follows_a_real_patient"] = compare(p, cohort, healthy)["correlation_with_cohort"]
    return 200, out


def handle_save_disease(request: dict) -> tuple[int, dict]:
    path = diseases.save_custom(request)
    prof = diseases.get(path.stem)
    print(f"saved new disease {path}", flush=True)
    return 200, {"name": prof["name"], "tab": prof["tab"], "tabs": diseases.tabs()}


def handle_suggest(service: CareService, request: dict) -> tuple[int, dict]:
    """Start the real search in a background thread; the page polls /api/suggest/status."""
    disease = str((request.get("patient") or {}).get("disorder") or request.get("disorder") or DEFAULTS["B"])
    category = category_of(disease)
    if category is None:
        return 400, {"error": f"'{disease}' is in neither category yet"}
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"log": "starting", "done": False, "failed": None, "result": None}

    def work() -> None:
        try:
            cfg, _ = service.config_for(**patient_args(request))   # the patient on the screen
            care, profile = service.care, service.profile(disease)

            def progress(step: str, msg: str) -> None:
                JOBS[job_id]["log"] = f"{step}: {msg}"
                print(f"  suggest {job_id} {step}: {msg}", flush=True)

            t0 = time.time()
            with SEARCH_LOCK:
                out = search_plan(cfg, care, profile, category, k=int(request.get("k") or 12),
                                  workers=WORKERS, quick=bool(request.get("quick")), progress=progress)
            JOBS[job_id].update(result=out, done=True, log=f"done in {time.time() - t0:.0f} s")
            b = out["what_it_buys"]
            print(f"suggest {job_id} {disease}: keeps {b['function_kept_percent']}%, "
                  f"{b['help_from_the_other_side_points']:+.1f} from the other side "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        except Exception as exc:                            # shown in the page, not a crash
            JOBS[job_id].update(failed=f"{type(exc).__name__}: {exc}", done=False)
            print(f"suggest {job_id} failed: {exc}", flush=True)

    threading.Thread(target=work, daemon=True).start()
    return 200, {"job": job_id}


def handle_status(request: dict) -> tuple[int, dict]:
    job = JOBS.get(str(request.get("job")))
    if job is None:
        return 404, {"error": "no such search"}
    return 200, {k: job[k] for k in ("log", "done", "failed", "result")}


def make_handler(first_page: str, service: CareService):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                print(f"(the page stopped waiting for {self.path})", flush=True)

        def do_GET(self):  # noqa: N802
            if self.path.split("#")[0].split("?")[0] in ("/", "/index.html"):
                self._send(200, first_page.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            routes = {
                "/api/predict": lambda r: handle_predict(service, r),
                "/api/simulate": lambda r: handle_simulate(service, r),
                "/api/diseases": lambda r: (200, {"tabs": service.diseases()}),
                "/api/intake": lambda r: handle_intake(service, r),
                "/api/risk": lambda r: timed("risk", lambda: service.risk(**patient_args(r))),
                "/api/options": lambda r: timed("options", lambda: service.options(WORKERS, **patient_args(r))),
                "/api/healthy": lambda r: timed("healthy side", lambda: service.healthy_side(WORKERS, **patient_args(r))),
                "/api/disease/save": handle_save_disease,
                "/api/reference": handle_reference,
                "/api/suggest": lambda r: handle_suggest(service, r),
                "/api/suggest/status": handle_status,
            }
            if self.path not in routes:
                return self._send(404, b"not found", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                status, body = routes[self.path](request)
            except Exception as exc:       # report it in the page instead of crashing the server
                status, body = 500, {"error": f"{type(exc).__name__}: {exc}"}
            self._send(status, json.dumps(body, separators=(",", ":"), default=float).encode("utf-8"),
                       "application/json")

        def log_message(self, *args):     # keep the console for results only
            pass

    return Handler


def free_port(start: int, move: bool) -> int:
    """The asked-for port, or a clear complaint.

    Moving to another port quietly is how a browser tab ends up showing a page from a server that is
    no longer there, with every button dead. So by default this stops instead.
    """
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", start)) != 0:
            return start
    if not move:
        raise SystemExit(
            f"Port {start} is already in use, probably by an older copy of this app.\n"
            f"  Stop it, or start this one with --port <other> (and open THAT address),\n"
            f"  or pass --any-port to let it pick the next free one.")
    for port in range(start + 1, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                print(f"NOTE: port {start} was busy, so this is on {port}. Open that address, "
                      f"not {start}.", flush=True)
                return port
    raise SystemExit("no free port found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--category", choices=["A", "B"], default="B", help="which category opens first")
    ap.add_argument("--disease", default=None)
    ap.add_argument("--config", default=str(ROOT / "configs" / "hcp_refined.yaml"))
    ap.add_argument("--care", default=str(ROOT / "configs" / "care.yaml"))
    ap.add_argument("--with-repair", action="store_true",
                    help="also simulate tissue repair (the earlier version); default = function kept only")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--warm", action="store_true",
                    help="pre-simulate the other diseases in the background (switching is then instant, "
                         "but the first minute of use can feel slow)")
    ap.add_argument("--any-port", action="store_true",
                    help="if the port is busy, move to the next free one instead of stopping")
    args = ap.parse_args()

    os.chdir(ROOT)   # config paths (data/processed/hcp_brain.npz) are relative to the project
    base = load_config(args.config)
    care = load_config(args.care)
    if not args.with_repair:
        care = deep_merge(care, load_config(ROOT / "configs" / "retain.yaml"))
        print("Function-kept mode: simulated repair is off (use --with-repair for the earlier version).",
              flush=True)
    # the frozen AI Help Predictor learned recovery WITH repair, so it is not used in this mode
    service = Swat3Service(base, care, **({} if args.with_repair else {"model_file": Path("none")}))
    disease = args.disease or DEFAULTS[args.category]
    print(f"Preparing the first patient ({disease}) ...", flush=True)
    prof = diseases.get(disease)
    payload = service.simulate(area=prof.get("default_area"), severity=float(prof.get("severity", 0.9)),
                              disorder=disease)
    cfg, _ = service.config_for(area=prof.get("default_area"),
                               severity=float(prof.get("severity", 0.9)), disorder=disease)
    page = swat3_page(cfg, payload)

    if args.warm:
        def warm() -> None:     # pre-simulate the other diseases so switching is instant
            t0 = time.time()
            for t in service.diseases():
                if category_of(t["name"]) is None:
                    continue
                while WAITING.is_set():     # somebody is waiting at the page: let them go first
                    time.sleep(0.5)
                try:
                    if service.warm_tabs(names=[t["name"]], lock=LOCK):
                        print(f"warmed: {t['tab']}  [{time.time() - t0:.0f} s]", flush=True)
                except Exception as exc:
                    print(f"could not warm {t['tab']}: {exc}", flush=True)
            print("Every disease in both categories is ready.", flush=True)
        threading.Thread(target=warm, daemon=True).start()

    port = free_port(args.port, args.any_port)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(page, service))
    print(f"Ready at http://127.0.0.1:{port}/\n"
          f"Category in the header, the four steps along the bottom, everything else as in the viewer.\n"
          f"Keep this window open. Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(f"http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
