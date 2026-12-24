"""The unattended multi-day run. Started by scripts/start_long_run.ps1 (a Windows task), so it needs neither Claude nor VS Code.

    python scripts/run_long.py

Steps run in three lanes at once. Every step saves as it goes; a finished step is skipped after a restart, a failed one is
retried up to 3 times. Progress: results/long_run/status.txt, log.txt and one log per step. Report: results/long_run/REPORT.md
"""
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
from run_pipeline import _alive, stay_awake  # noqa: E402

RUN = ROOT / "results" / "long_run"
PY, GPU, ANTS = (str(ROOT / v / "Scripts" / "python.exe") for v in (".venv", ".venv-gpu", ".venv-ants"))
# name: (lane, python, arguments, steps that must be over first, must those have succeeded?)
STEPS = {
    "healthy": ("model", PY, ["scripts/healthy_homotopic.py"], [], True),
    "gpu_fit": ("model", GPU, ["scripts/gpu_fit.py"], ["healthy"], True),
    "refined": ("model", PY, ["scripts/make_refined_config.py"], ["gpu_fit"], True),
    "retention": ("model", PY, ["scripts/retention.py", "--seeds", "5", "--workers", "8"], ["refined"], False),
    "arc_patients": ("patients", ANTS, ["scripts/arc_patients.py", "--workers", "3"], [], True),
    "arc_retention": ("patients", PY, ["scripts/arc_retention.py"], ["arc_patients", "refined"], False),
    "eeg_health": ("eeg", PY, ["scripts/train_eeg_health_model.py"], [], True),
}
LOCK = threading.Lock()
NOW = {}


def say(msg):
    with LOCK, open(RUN / "log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def state(n):
    return "done" if (RUN / f"{n}.done").exists() else "failed" if (RUN / f"{n}.failed").exists() else NOW.get(n, "waiting")


def status():
    with LOCK:
        (RUN / "status.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n" + "\n".join(f"{n:14s} {state(n)}" for n in STEPS) + "\n")


def run_step(n):
    _, py, args, needs, strict = STEPS[n]
    while any(state(x) not in ("done", "failed") for x in needs):
        time.sleep(20)
    if strict and any(state(x) == "failed" for x in needs):
        (RUN / f"{n}.failed").write_text("a step it needs failed")
        say(f"{n}: skipped, a step it needs failed")
        return
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT / "src"))
    for attempt in range(1, 4):
        NOW[n] = f"running (try {attempt}, since {datetime.now():%a %H:%M})"
        status()
        say(f"{n}: started, try {attempt}")
        t0 = time.time()
        with open(RUN / f"{n}.log", "a", encoding="utf-8") as log:
            rc = subprocess.run([py, *args], stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
        say(f"{n}: exit {rc} after {(time.time() - t0) / 60:.1f} min")
        if rc == 0:
            (RUN / f"{n}.done").write_text(f"{datetime.now():%Y-%m-%d %H:%M}")
            return
        time.sleep(300 * attempt)
    (RUN / f"{n}.failed").write_text(f"{datetime.now():%Y-%m-%d %H:%M}")


def report():
    out = ["# Results of the unattended run", "", f"Updated {datetime.now():%Y-%m-%d %H:%M}.", "", "| Step | State |", "|---|---|"]
    out += [f"| {n} | {state(n)} |" for n in STEPS]
    for f in ("homotopic/healthy.md", "gpu_fit/summary.md", "arc/summary.md", "retention/summary.md", "models/eeg_health/report.md"):
        p = ROOT / "results" / f
        out += ["", "---", "", p.read_text(encoding="utf-8").replace("\n## ", "\n### ").replace("# ", "## ", 1) if p.exists()
                else f"*(no result yet: results/{f})*"]
    (RUN / "REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def lane(name):
    for n, s in STEPS.items():
        if s[0] == name and state(n) not in ("done", "failed"):
            try:
                run_step(n)
            except Exception as e:  # noqa: BLE001
                (RUN / f"{n}.failed").write_text(repr(e))
                say(f"{n}: crashed {e!r}")
            NOW.pop(n, None)
            status()
            report()


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if all(state(n) in ("done", "failed") for n in STEPS):
        return
    lock = RUN / "running.lock"
    if lock.exists() and lock.read_text().strip().isdigit() and _alive(int(lock.read_text())):
        return
    lock.write_text(str(os.getpid()))
    stay_awake(True)
    try:
        say("run started")
        ts = [threading.Thread(target=lane, args=(x,)) for x in dict.fromkeys(s[0] for s in STEPS.values())]
        [t.start() for t in ts]
        while any(t.is_alive() for t in ts):
            stay_awake(True)
            time.sleep(30)
        say("all steps are over")
        report()
        status()
    finally:
        stay_awake(False)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
