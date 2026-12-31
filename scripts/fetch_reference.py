"""Download the REFERENCE COHORTS: real people to lay a new patient over.

    python scripts/fetch_reference.py --scores-only     # just the clinical scores (seconds)
    python scripts/fetch_reference.py                   # the recordings too (tens of GB, resumable)

One cohort per disease category, each open and with no access request, so the tool can say where a
new patient sits among people who really have the disease:

  CATEGORY A  detect, then strengthen
    ds004504   resting EEG, 36 Alzheimer's + 23 frontotemporal + 29 healthy, each with an MMSE
               (Miltiadous 2023, OpenNeuro, CC0). Already on disk: external/ds004504.
    ds005874   motor neurone disease: 36 MND (32 ALS) + 23 controls, structural and resting fMRI
               (OpenNeuro, CC0). The motor-neurone reference, which we had nothing for.

  CATEGORY B  restore the connection
    arc        Aphasia Recovery Cohort: 230+ stroke patients, lesion masks and WAB-AQ. On disk.
    rehandbci  19 stroke patients over up to 30 rehabilitation sessions, with FMA-UE and ARAT
               (Figshare 32319159). Real MOVEMENT outcomes, which ARC does not have (R3-TODO-2).
    fnirseeg   16 post-stroke patients over 84 sessions, paretic and intact hand, with Fugl-Meyer
               and ARAT (Figshare 28904942).
    hsstroke   14 chronic stroke patients, upper-limb motor imagery EEG, with Fugl-Meyer
               (Figshare 30747806).

The scores files are tiny and come first, so the reference bands can be built before the recordings
have finished arriving. Everything lands in external/ (git-ignored, never edited, never committed);
no personal data is ever committed or sent anywhere.
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
EXT = ROOT / "external"
UA = {"User-Agent": "research-downloader/1.0"}
FIGSHARE = "https://api.figshare.com/v2/articles/{}"

from fetch_open_data import OUT, fetch, log, s3_list, set_status  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)   # the shared log lives here (results/downloads)

# Figshare cohorts: article id, and which files are the scores (always fetched) vs recordings.
FIGSHARE_SETS = {
    "rehandbci": {"id": 32319159, "scores": (".xlsx", ".tsv", ".csv", ".txt", ".json"),
                  # one zip per patient (P1..P19): their rehabilitation sessions, ~14 GB in all
                  "recordings": tuple(f"P{i}.zip" for i in range(1, 20))},
    "fnirseeg": {"id": 28904942, "scores": (".xlsx", ".tsv", ".csv", ".txt", ".ipynb"),
                 "recordings": ("EEG_FIF.zip",)},     # the .fif EEG only: the fNIRS is not used
    "hsstroke": {"id": 30747806, "scores": (".tsv", ".json", ".csv", ".txt")},
}


def figshare_files(article: int) -> list[dict]:
    req = urllib.request.Request(FIGSHARE.format(article), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r).get("files", [])


def get_figshare(name: str, spec: dict, scores_only: bool) -> None:
    out = EXT / name
    out.mkdir(parents=True, exist_ok=True)
    files = figshare_files(spec["id"])
    wanted = []
    for f in files:
        is_score = f["name"].lower().endswith(spec["scores"])
        is_rec = f["name"] in spec.get("recordings", ())
        if is_score or (is_rec and not scores_only):
            wanted.append(f)
    log(f"{name}: {len(wanted)} of {len(files)} files, "
        f"{sum(f['size'] for f in wanted) / 1e9:.2f} GB")
    for i, f in enumerate(wanted, 1):
        set_status(name, state="downloading", file=f["name"], done=i - 1, total=len(wanted))
        fetch(f["download_url"], out / f["name"], f["size"])
        log(f"  {name} {i}/{len(wanted)} {f['name']} ({f['size'] / 1e6:.1f} MB)")
    set_status(name, state="done", done=len(wanted), total=len(wanted))


def mind_keep(key: str) -> bool:
    """ds007857 (MiND): the PLACEBO session only - the other sessions are under a drug, which would
    change the resting signal for a reason that has nothing to do with memory."""
    low = key.lower()
    if low.endswith((".tsv", ".json", ".txt", "readme", "changes")):
        return True
    if "/code/" in low:
        return False
    if "ses-placebo" not in low and "/ses-" in low:
        return False
    return low.endswith("_t1w.nii.gz") or ("task-rest" in low and low.endswith("_bold.nii.gz"))


def ad_eeg_keep(key: str) -> bool:
    """ds006036: the eyes-open EEG companion to ds004504, scored tables and all."""
    low = key.lower()
    return low.endswith((".tsv", ".json", ".txt", ".set", ".fdt", "readme", "changes"))


def mnd_keep(key: str) -> bool:
    """ds005874: the resting scans, the anatomy and the tables. Task scans are not used."""
    low = key.lower()
    if low.endswith((".tsv", ".json", ".txt", "readme", "changes")):
        return True
    if "/derivatives/" in low or "/code/" in low:
        return False
    return ("_t1w." in low or "_t2w." in low or "task-rest" in low or "_bold." in low and "rest" in low)


def get_openneuro(name: str, ds: str, keep, scores_only: bool) -> None:
    out = EXT / name
    items = s3_list(f"{ds}/")
    small = [(k, s) for k, s in items if k.lower().endswith((".tsv", ".json", ".txt"))
             or k.endswith(("README", "CHANGES"))]
    chosen = small if scores_only else [(k, s) for k, s in items if keep(k)]
    log(f"{name}: {len(chosen)} of {len(items)} objects, {sum(s for _, s in chosen) / 1e9:.2f} GB")
    for i, (key, size) in enumerate(sorted(chosen, key=lambda x: x[1]), 1):
        dest = out / key[len(ds) + 1:]
        set_status(name, state="downloading", file=dest.name, done=i - 1, total=len(chosen))
        fetch(f"https://s3.amazonaws.com/openneuro.org/{key}", dest, size)
        if i % 20 == 0 or i == len(chosen):
            log(f"  {name} {i}/{len(chosen)}")
    set_status(name, state="done", done=len(chosen), total=len(chosen))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-only", action="store_true",
                    help="only the clinical score tables (seconds, enough to build the bands)")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    want = set(args.only) if args.only else {"mnd", "mind", "adeeg2", *FIGSHARE_SETS}

    for name, ds, keep in (("mnd", "ds005874", mnd_keep),
                           ("adeeg2", "ds006036", ad_eeg_keep),
                           ("mind", "ds007857", mind_keep)):
        if name not in want:
            continue
        try:
            get_openneuro(name, ds, keep, args.scores_only)
        except Exception as exc:
            log(f"{name} failed: {exc}")
    for name, spec in FIGSHARE_SETS.items():
        if name not in want:
            continue
        try:
            get_figshare(name, spec, args.scores_only)
        except Exception as exc:
            log(f"{name} failed: {exc}")
    log("reference cohorts: finished this pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
