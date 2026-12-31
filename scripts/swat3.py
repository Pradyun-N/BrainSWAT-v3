"""BRAIN SWAT v3: the clinician-facing tool, as its own application.

    python scripts/swat3.py                      # starts on http://127.0.0.1:8790/
    python scripts/swat3.py --port 8791 --no-open

A SEPARATE app from scripts/explore.py, which is left exactly as it is. Built to the v3 mock-up:
  * one screen; the disease CATEGORY is chosen in the header
      A  detect, then strengthen   (Alzheimer's, Parkinson's, ALS)
      B  restore the connection    (stroke, TBI, tumour, MS)
  * the two hemispheres are always on screen: separate or together, with the real bridge fibres,
    and the run can be played day by day;
  * the four steps are tabs along the bottom: identify, evaluate, predict and simulate, recommend.

Everything it shows is this project's own model: the same meshes, the same 360 Glasser areas, the
same simulation. "Suggest a plan" runs the real search in src/brain_model/suggest.py, so the app and
`python scripts/suggest.py` give the same answer. Simulated tissue repair is off, so the output is
function KEPT, never healing.

It serves on this laptop only (127.0.0.1). Keep this window open; press Ctrl+C to stop.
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
from brain_model.patient import deep_merge  # noqa: E402
from brain_model.planning import variant, with_targets  # noqa: E402
from brain_model.simulation.outcome import healthy_reference, run_patient  # noqa: E402
from brain_model.suggest import build_config, category_of, search_plan  # noqa: E402
from brain_model.visualization.swat3_view import swat3_page, swat3_payload  # noqa: E402

LOCK = threading.Lock()          # one simulation at a time: they are CPU-bound
JOBS: dict = {}                  # the suggestion searches, which take minutes
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 2))
DEFAULTS = {"A": "alzheimers", "B": "stroke"}


def patient_payload(disease: str, severity: float | None, days: int | None, config: str, care_file: str) -> dict:
    """Simulate one disease's default patient and build everything the page needs (no meshes)."""
    cfg, care, patient, profile = build_config(disease=disease, severity=severity, days=days,
                                               config=config, care_file=care_file)
    with LOCK:
        payload = swat3_payload(cfg, profile, patient)
    return payload


def handle_patient(request: dict, opts: dict) -> tuple[int, dict]:
    disease = str(request.get("disease") or DEFAULTS["B"])
    if diseases.get(disease) is None:
        return 400, {"error": f"unknown disease '{disease}'"}
    if category_of(disease) is None:
        return 400, {"error": f"'{disease}' is in neither category yet (see brain_model.suggest.CATEGORY)"}
    t0 = time.time()
    sev = request.get("severity")
    payload = patient_payload(disease, float(sev) if sev is not None else None,
                              request.get("days"), opts["config"], opts["care"])
    print(f"patient {disease}: {len(payload['meta']['care']['damage_map'])} damaged areas "
          f"[{time.time() - t0:.1f} s]", flush=True)
    return 200, payload


def handle_plan(request: dict, opts: dict) -> tuple[int, dict]:
    """One plan the clinician set by hand: simulate it and return its measures."""
    disease = str(request.get("disease") or DEFAULTS["B"])
    if diseases.get(disease) is None:
        return 400, {"error": f"unknown disease '{disease}'"}
    cfg, _, _, _ = build_config(disease=disease, severity=request.get("severity"),
                                config=opts["config"], care_file=opts["care"])
    mode = str(request.get("mode") or "physical")
    mode_value = [m.strip() for m in mode.split("+")] if "+" in mode else mode
    day = int(request.get("start_day") or 7)
    plan = variant(cfg, therapy={"mode": mode_value, "start_day": day}, stimulation={"start_day": day})
    area = request.get("area")
    strength = float(request.get("strength") or 0.0)
    if area and abs(strength) > 1e-6:
        plan = with_targets(plan, [{"area": str(area), "strength": strength}])
    t0 = time.time()
    with LOCK:
        m, _ = run_patient(plan, healthy_reference(plan))
    print(f"plan {disease}: {mode}, {area} {strength:+.2f}, day {day} -> kept "
          f"{m['final_function'] * 100:.1f}%  [{time.time() - t0:.1f} s]", flush=True)
    return 200, {"final_function": m["final_function"], "lowest_function": m["lowest_function"],
                 "weekly_function": m["weekly_function"], "weeks_to_goal": m["weeks_to_goal"],
                 "label": "MODEL"}


def handle_suggest(request: dict, opts: dict) -> tuple[int, dict]:
    """Start the real search in a background thread; the page polls /api/suggest/status."""
    disease = str(request.get("disease") or DEFAULTS["B"])
    category = category_of(disease)
    if category is None:
        return 400, {"error": f"'{disease}' is in neither category"}
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"log": "starting", "done": False, "failed": None, "result": None}

    def work() -> None:
        try:
            cfg, care, _, profile = build_config(disease=disease, severity=request.get("severity"),
                                                 config=opts["config"], care_file=opts["care"])

            def progress(step: str, msg: str) -> None:
                JOBS[job_id]["log"] = f"{step}: {msg}"
                print(f"  suggest {job_id} {step}: {msg}", flush=True)

            t0 = time.time()
            with LOCK:
                out = search_plan(cfg, care, profile, category, k=int(request.get("k") or 12),
                                  workers=WORKERS, quick=bool(request.get("quick")), progress=progress)
            JOBS[job_id].update(result=out, done=True,
                                log=f"done in {time.time() - t0:.0f} s")
            b = out["what_it_buys"]
            print(f"suggest {job_id} {disease}: keeps {b['function_kept_percent']}%, "
                  f"{b['help_from_the_other_side_points']:+.1f} from the other side "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        except Exception as exc:                                  # shown in the page, not a crash
            JOBS[job_id].update(failed=f"{type(exc).__name__}: {exc}", done=False)
            print(f"suggest {job_id} failed: {exc}", flush=True)

    threading.Thread(target=work, daemon=True).start()
    return 200, {"job": job_id}


def handle_status(request: dict) -> tuple[int, dict]:
    job = JOBS.get(str(request.get("job")))
    if job is None:
        return 404, {"error": "no such search"}
    return 200, {k: job[k] for k in ("log", "done", "failed", "result")}


def make_handler(first_page: str, opts: dict):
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
                "/api/patient": lambda r: handle_patient(r, opts),
                "/api/plan": lambda r: handle_plan(r, opts),
                "/api/suggest": lambda r: handle_suggest(r, opts),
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


def free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("no free port found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--category", choices=["A", "B"], default="B", help="which category opens first")
    ap.add_argument("--disease", default=None)
    ap.add_argument("--severity", type=float, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--config", default=str(ROOT / "configs" / "hcp_refined.yaml"))
    ap.add_argument("--care", default=str(ROOT / "configs" / "care.yaml"))
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    os.chdir(ROOT)   # config paths (data/processed/hcp_brain.npz) are relative to the project
    opts = {"config": args.config, "care": args.care}
    disease = args.disease or DEFAULTS[args.category]
    print(f"Brain SWAT v3. Retained-function mode: simulated repair is off, so the output is "
          f"function KEPT.\nPreparing the first patient ({disease}) ...", flush=True)
    payload = patient_payload(disease, args.severity, args.days, args.config, args.care)
    cfg, _, _, _ = build_config(disease=disease, severity=args.severity, days=args.days,
                               config=args.config, care_file=args.care)
    page = swat3_page(cfg, payload)
    port = free_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(page, opts))
    print(f"Ready at http://127.0.0.1:{port}/\n"
          f"Pick the category in the header, then walk the four tabs along the bottom.\n"
          f"Keep this window open. Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(f"http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
