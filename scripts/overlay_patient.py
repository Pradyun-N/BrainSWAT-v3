"""Lay ONE patient over the reference cohorts: how close are they to healthy, and to real patients?

    python scripts/overlay_patient.py external/arc_fc/M2002.npz
    python scripts/overlay_patient.py external/arc_fc/M2002.npz --cohort stroke --json

The file is a scan already turned into the 360 area signals (key `ts`, time x 360), the same form
scripts/arc_patients.py and scripts/healthy_homotopic.py write. The bands come from
scripts/build_reference.py; they are built from the TRAINING half of each cohort, so a patient in the
testing half is never compared with themselves.

What it prints:
  * how closely this brain's left-right pattern follows a healthy brain, and a real patient's;
  * how many of the 180 area pairs sit below the healthy band (the extent);
  * where the patient's overall left-right correlation falls among healthy people (0-100);
  * the ten weakest area pairs, by name, which is where the plan starts looking.

It says where the patient sits among real people. It is not a diagnosis.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from brain_model.reference import compare, load_band, profile_summary, twin_profile  # noqa: E402

BANDS = ROOT / "results" / "reference"


def area_names() -> list[str]:
    try:
        with np.load(ROOT / "data" / "processed" / "hcp_brain.npz", allow_pickle=True) as d:
            for key in ("area_names", "names", "labels"):
                if key in d.files:
                    return [str(x) for x in d[key]][:180]
    except Exception:
        pass
    return [f"area {i + 1}" for i in range(180)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", help="a .npz with key ts (time x 360), as written by scripts/arc_patients.py")
    ap.add_argument("--cohort", default="stroke", help="which patient cohort to compare with (stroke)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    with np.load(args.scan, allow_pickle=True) as d:
        if "ts" not in d.files:
            print(f"{args.scan} has no `ts`: it is not an area-signal file")
            return 2
        profile = twin_profile(d["ts"])
    healthy = load_band(BANDS / "healthy.npz")
    cohort = load_band(BANDS / f"{args.cohort}.npz") if (BANDS / f"{args.cohort}.npz").exists() else healthy

    vs_healthy = compare(profile, healthy, healthy)
    vs_cohort = compare(profile, cohort, healthy)
    names = area_names()
    weak = profile_summary(profile)["weakest_areas"]
    out = {"scan": Path(args.scan).name,
           "areas_measured": profile_summary(profile)["areas_measured"],
           "mean_twin_r": vs_healthy["mean_twin_r"],
           "healthy_cohort": {"people": healthy["n_people"], "mean_twin_r": vs_healthy["cohort_mean_twin_r"]},
           "patient_cohort": {"name": args.cohort, "people": cohort["n_people"],
                              "mean_twin_r": vs_cohort["cohort_mean_twin_r"]},
           "follows_a_healthy_brain": vs_healthy["correlation_with_cohort"],
           "follows_a_real_patient": vs_cohort["correlation_with_cohort"],
           "areas_below_healthy_band": vs_healthy["areas_below_healthy_band"],
           "extent_percent": vs_healthy["extent_percent"],
           "wellness_percentile": vs_healthy["wellness_percentile"],
           "weakest_area_pairs": [names[i] for i in weak]}
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{out['scan']}: {out['areas_measured']} of 180 area pairs measured")
    print(f"  left-right correlation          r = {out['mean_twin_r']:.3f} "
          f"(healthy people {out['healthy_cohort']['mean_twin_r']:.3f}, "
          f"{args.cohort} patients {out['patient_cohort']['mean_twin_r']:.3f})")
    print(f"  follows a healthy pattern       r = {out['follows_a_healthy_brain']:.3f}")
    print(f"  follows a real {args.cohort:<16} r = {out['follows_a_real_patient']:.3f}")
    print(f"  area pairs below healthy band   {out['areas_below_healthy_band']} "
          f"({out['extent_percent']:.0f}% of those measured)")
    print(f"  among healthy people            {out['wellness_percentile']:.0f} out of 100")
    print("  weakest pairs: " + ", ".join(out["weakest_area_pairs"][:6]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
