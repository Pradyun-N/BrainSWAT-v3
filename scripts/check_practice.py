"""CHECK: does practice alone really end BELOW no therapy at all?

The first suggestion run (2026-12-30) put standard care (physical practice) a couple of points
under doing nothing, for both categories. Two points is close to the run-to-run noise, so this
script runs the same two plans over several noise seeds and prints both, with the spread.

    python scripts/check_practice.py --patient configs/patients/left_6d_stroke.yaml --seeds 0 1 2

If the gap is inside the spread, it is noise and the ranking is safe. If practice is consistently
lower, something in how practice is applied needs looking at before any plan is recommended.
"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from brain_model import diseases  # noqa: E402
from brain_model.patient import deep_merge, load_patient, patient_config  # noqa: E402
from brain_model.planning import run_plans, variant  # noqa: E402
from brain_model.simulation.outcome import without_care  # noqa: E402
from brain_model.utils import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default=None)
    ap.add_argument("--disease", default=None)
    ap.add_argument("--severity", type=float, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--strengths", type=float, nargs="*", default=[],
                    help="also run practice at these practice-input strengths (0 should equal no therapy)")
    ap.add_argument("--config", default="configs/hcp_refined.yaml")
    ap.add_argument("--care", default="configs/care.yaml")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    care = deep_merge(load_config(args.care), load_config("configs/retain.yaml"))
    if args.patient:
        patient = load_patient(args.patient)
    else:
        patient = diseases.make_patient(diseases.get(args.disease or "alzheimers"), severity=args.severity)
    cfg = patient_config(load_config(args.config), care, patient)

    jobs = []
    for seed in args.seeds:
        jobs.append((f"no therapy, seed {seed}", "none", variant(without_care(cfg), seed=int(seed))))
        jobs.append((f"practice, seed {seed}", "practice",
                     variant(cfg, therapy={"mode": "physical"}, seed=int(seed))))
    for st in args.strengths:
        jobs.append((f"practice at strength {st:.2f}", f"s{st:.2f}",
                     variant(cfg, therapy={"mode": "physical", "strength": float(st)},
                             seed=int(args.seeds[0]))))
    print(f"{len(jobs)} runs: {len(args.seeds)} seeds x (no therapy, practice)"
          f"{f' + {len(args.strengths)} practice strengths' if args.strengths else ''} ...", flush=True)
    rows = run_plans(jobs, args.workers)

    for kind in ("none", "practice"):
        vals = np.array([r["final_function"] for r in rows if r["kind"] == kind]) * 100
        print(f"{kind:9s} function kept {vals.mean():6.2f}%  (spread {vals.min():.2f} to {vals.max():.2f} "
              f"over {len(vals)} seeds)")
    gap = (np.mean([r["final_function"] for r in rows if r["kind"] == "practice"])
           - np.mean([r["final_function"] for r in rows if r["kind"] == "none"])) * 100
    spread = np.ptp([r["final_function"] for r in rows if r["kind"] == "none"]) * 100
    print(f"\npractice minus no therapy: {gap:+.2f} points; the no-therapy spread alone is {spread:.2f} points")
    print("INSIDE THE NOISE" if abs(gap) <= spread else "LARGER THAN THE NOISE: worth looking into")
    if args.strengths:
        print("\nDoes the drop scale with how hard the patient practises?")
        for st in args.strengths:
            v = [r["final_function"] for r in rows if r["kind"] == f"s{st:.2f}"]
            print(f"  practice strength {st:.2f}: {v[0] * 100:6.2f}% kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())
