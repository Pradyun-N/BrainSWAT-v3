"""Build the REFERENCE BANDS: real people a new patient can be laid over.

    python scripts/build_reference.py              # all cohorts on disk
    python scripts/build_reference.py --only healthy stroke

Cohorts (each open data, already in external/, read only, never committed):
  healthy   ABIDE controls, resting fMRI, 360 Glasser areas      -> the healthy band ("wellness")
  stroke    Aphasia Recovery Cohort, with WAB-AQ language scores  -> category B band
  alz       OpenNeuro ds004504 resting EEG, with MMSE             -> category A band (electrode features)

For each cohort it splits the people into a TRAINING half and a TESTING half by a hash of their id,
builds the band from the TRAINING half only, and saves:
  results/reference/<cohort>.npz     the band (percentiles per area)
  results/reference/people.csv       one row per person: cohort, split, mean twin r, clinical score (no ids)
  results/reference/report.md        what was built, in plain language

scripts/evaluate_reference.py then measures, on the TESTING half only, how well these tell patients
from healthy people and how well they track the real clinical score.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from brain_model.reference import (Person, build_band, load_fmri_people, person_split,  # noqa: E402
                                   profile_summary, save_band, twin_profile)

EXT, OUT = ROOT / "external", ROOT / "results" / "reference"
FEAT_EEG = ROOT / "results" / "features" / "ds004504.csv"


def wab_scores() -> dict[str, float]:
    """Kept language (Western Aphasia Battery quotient) per ARC patient."""
    path = EXT / "arc" / "participants.tsv"
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for r in csv.DictReader(path.open(newline=""), delimiter="\t"):
        try:
            out[r["participant_id"][4:]] = float(r["wab_aq"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def healthy_ids() -> set[str]:
    """ABIDE file ids of the CONTROL group (DX_GROUP 2 = no autism diagnosis)."""
    path = EXT / "abide" / "phenotypes.csv"
    keep: set[str] = set()
    if not path.exists():
        return keep
    for r in csv.DictReader(path.open(newline="", encoding="utf-8", errors="replace")):
        if str(r.get("DX_GROUP", "")).strip() == "2":
            keep.add(str(r.get("FILE_ID", "")).strip())
    return {k for k in keep if k and k != "no_filename"}


def healthy_people(limit: int | None) -> list[Person]:
    """Only people the ABIDE table calls controls (DX_GROUP 2), matched by file id."""
    ok = healthy_ids()
    people = load_fmri_people(EXT / "abide" / "ts", "healthy", "healthy", "", limit=None)
    kept = [p for p in people if not ok or p.id in ok]
    return kept[:limit] if limit else kept


def eeg_people() -> list[Person]:
    """Category A: one person per row of the EEG feature table, profile = the feature vector."""
    if not FEAT_EEG.exists():
        return []
    rows = list(csv.DictReader(FEAT_EEG.open(newline="")))
    drop = {"participant_id", "Gender", "Age", "Group", "MMSE"}
    cols = [c for c in rows[0] if c not in drop]
    # the group (A / F / C) and the memory score live in the dataset's own table, not in the features
    who = {r["participant_id"]: r
           for r in csv.DictReader((EXT / "ds004504" / "participants.tsv").open(newline=""),
                                   delimiter="\t")} if (EXT / "ds004504" / "participants.tsv").exists() else {}
    people = []
    for r in rows:
        pid = r["participant_id"]
        r = {**who.get(pid, {}), **r}
        grp = {"A": "alzheimers", "F": "frontotemporal", "C": "healthy"}.get(r.get("Group", ""), "")
        vec = np.array([float(r[c]) if r[c] not in ("", "nan") else np.nan for c in cols])
        try:
            mmse = float(r.get("MMSE", ""))
        except ValueError:
            mmse = None
        people.append(Person(id=pid, cohort="alz_eeg", category="A", group=grp,
                             split=person_split(pid, "alz_eeg"), profile=vec,
                             score=mmse, score_name="MMSE", extras={"age": r.get("Age", "")}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "alz_eeg_features.json").write_text(json.dumps(cols, indent=1))
    return people


def report(groups: dict[str, list[Person]], bands: dict[str, dict]) -> str:
    lines = ["# Reference cohorts: real people to lay a patient over", "",
             "Each band is built from the TRAINING half only. The testing half is kept back so",
             "scripts/evaluate_reference.py can measure how well the comparison really works.", "",
             "| Cohort | People | Train | Test | With a clinical score | Average twin correlation |",
             "|---|---|---|---|---|---|"]
    for name, people in groups.items():
        if not people:
            continue
        tr = sum(p.split == "train" for p in people)
        scored = sum(p.score is not None for p in people)
        means = [profile_summary(p.profile)["mean_twin_r"] for p in people]
        m = float(np.nanmean(means)) if name != "alz" else float("nan")
        lines.append(f"| {name} | {len(people)} | {tr} | {len(people) - tr} | {scored} | "
                     + (f"r = {m:.3f}" if np.isfinite(m) else "n/a (EEG features, not areas)") + " |")
    lines += ["", "## What each band holds", ""]
    for name, band in bands.items():
        lines.append(f"* **{name}**: {band['n_people']} training people, {band['areas']} measures per person; "
                     f"5th-95th percentile kept per measure.")
    lines += ["", "Areas a scan could not measure stay missing: they are never filled in.", "",
              "No personal identifier is written to results/. The recordings stay in external/."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="cap the people per cohort (a quick check)")
    args = ap.parse_args()
    want = set(args.only) if args.only else {"healthy", "stroke", "alz"}
    OUT.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Person]] = {}
    if "healthy" in want:
        groups["healthy"] = healthy_people(args.limit)
        print(f"healthy: {len(groups['healthy'])} people")
    if "stroke" in want:
        groups["stroke"] = load_fmri_people(EXT / "arc_fc", "stroke", "stroke", "B",
                                            scores=wab_scores(), score_name="WAB-AQ", limit=args.limit)
        print(f"stroke: {len(groups['stroke'])} people")
    if "alz" in want:
        groups["alz"] = eeg_people()
        print(f"alz: {len(groups['alz'])} people")

    bands: dict[str, dict] = {}
    for name, people in groups.items():
        if not people:
            continue
        band = build_band(people, "train")
        save_band(band, OUT / f"{name}.npz")
        bands[name] = band
        print(f"  {name} band: {band['n_people']} training people, {band['areas']} measures")

    rows = [p.as_row() for people in groups.values() for p in people]
    if rows:
        keys = sorted({k for r in rows for k in r} - {"id"})
        with (OUT / "people.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for i, r in enumerate(rows):
                w.writerow({k: r.get(k) for k in keys})
    (OUT / "report.md").write_text(report(groups, bands), encoding="utf-8")
    print(f"wrote {OUT / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
