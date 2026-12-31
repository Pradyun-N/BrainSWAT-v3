"""SUGGEST on the command line: the tool's own answer for one patient.

    python scripts/suggest.py --category A --workers 3          # detect, then strengthen (Alzheimer's)
    python scripts/suggest.py --category B --patient configs/patients/left_6d_stroke.yaml

The search itself lives in `src/brain_model/suggest.py`, so the Brain SWAT v3 app
(`scripts/swat3.py`) gives exactly the same answer as this command. Output:
`results/suggest/<name>/suggestion.json`, every number labelled MODEL.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from brain_model.patient import load_patient  # noqa: E402
from brain_model.suggest import build_config, search_plan  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=["A", "B"], required=True)
    ap.add_argument("--patient", default=None, help="a patient yaml")
    ap.add_argument("--disease", default=None, help="a disease profile name (default: alzheimers for A, stroke for B)")
    ap.add_argument("--severity", type=float, default=None)
    ap.add_argument("--days", type=int, default=None, help="how many days to simulate")
    ap.add_argument("--config", default="configs/hcp_refined.yaml")
    ap.add_argument("--care", default="configs/care.yaml")
    ap.add_argument("--k", type=int, default=12, help="healthy-side areas to try")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.disease and not args.patient:
        args.disease = "alzheimers" if args.category == "A" else "stroke"

    patient = load_patient(args.patient) if args.patient else None
    cfg, care, patient, profile = build_config(disease=args.disease, patient=patient,
                                               severity=args.severity, days=args.days,
                                               config=args.config, care_file=args.care)
    name = Path(args.patient).stem if args.patient else f"{args.category}_{args.disease}"
    out_dir = Path(args.out or f"results/suggest/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"PATIENT   {cfg['patient']['name']}: {cfg['patient']['disorder']}, "
          f"{cfg['lesion']['hemisphere']} side, job '{cfg['therapy']['function']}', "
          f"{cfg['care']['days']} days simulated", flush=True)
    out = search_plan(cfg, care, profile, args.category, k=args.k, workers=args.workers,
                      quick=args.quick,
                      progress=lambda step, msg: print(f"{step.upper():9s} {msg}", flush=True))

    (out_dir / "suggestion.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    b, s = out["what_it_buys"], out["suggestion"]
    where = ", ".join(f"{t['area']} {t['strength']:+.2f}" for t in s["targets"]) or "no stimulation"
    print(f"\nSUGGESTED {s['plan_text']} ({where}), from day {s['start_day']}")
    print(f"KEEPS     {b['function_kept_percent']:.1f}% of the job "
          f"({b['function_kept_points_vs_no_plan_same_hours']:+.1f} vs no plan on the same hours, "
          f"{b['help_from_the_other_side_points']:+.1f} of it from the other side)")
    print(f"IMPROVES  {b['improvement_points']:+.1f} points back from the worst week "
          f"({b['improvement_points_vs_no_plan_same_hours']:+.1f} vs no plan, "
          f"{b['improvement_from_the_other_side_points']:+.1f} of it from the other side)")
    if b["months_later_overall"] is not None:
        print(f"DELAYS    {b['months_later_overall']} months per Braak stage")
    print(f"Saved {out_dir / 'suggestion.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
