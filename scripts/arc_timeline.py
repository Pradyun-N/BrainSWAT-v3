"""EVERY resting scan of every ARC patient, not just the one nearest the lesion map.

scripts/arc_patients.py keeps one scan per person, which gives a snapshot. This script processes
all of them, so a person with several visits becomes a TIMELINE: how their left-right link changed
between scans. 96 of the 230 patients have two or more resting scans (498 scans in total), and the
data streams from OpenNeuro ds004884, so no new agreement is needed.

Output: external/arc_sessions/<subject>_<session>.npz, one per scan, with the same contents as
arc_patients writes (area time series, lesion map, and a meta block).

    python scripts/arc_timeline.py --workers 3          # resumable: finished scans are skipped
    python scripts/arc_timeline.py --limit 6            # a short try first
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import arc_patients as ap  # noqa: E402

OUT = ROOT / "external" / "arc_sessions"


def jobs() -> list[dict]:
    """One job per (subject, resting scan). The lesion map, T1 and T2 come from the subject."""
    listing = ap.WORK / "listing.json"
    if not listing.exists():
        from fetch_open_data import s3_list
        listing.write_text(json.dumps(s3_list("ds004884/")))
    by = defaultdict(lambda: defaultdict(list))
    for key, size in json.loads(listing.read_text()):
        m = re.search(r"sub-(\w+?)/ses-(\w+?)/", key)
        if not m or not key.endswith(".nii.gz"):
            continue
        kind = ("mask" if "desc-lesion_mask" in key else "t1" if key.endswith("_T1w.nii.gz") else
                "t2" if key.endswith("_T2w.nii.gz") else
                "rest" if "task-rest" in key and key.endswith("_bold.nii.gz") else None)
        if kind:
            by[m[1]][kind].append((int(re.sub(r"\D", "", m[2])), key, size))

    out = []
    for sub, d in sorted(by.items()):
        if not all(d[k] for k in ("mask", "t1", "t2", "rest")):
            continue
        ses, mask, msize = d["mask"][0]
        t2name = Path(mask).name.replace("_desc-lesion_mask", "")
        t2 = next((x for x in d["t2"] if Path(x[1]).name == t2name), None)
        if t2 is None:
            continue
        t1 = min(d["t1"], key=lambda x: (abs(x[0] - ses), -x[2]))
        seen = set()
        for n, key, size in sorted(d["rest"]):
            if n in seen:                      # one scan a session: the largest
                continue
            seen.add(n)
            biggest = max((x for x in d["rest"] if x[0] == n), key=lambda x: x[2])
            out.append({"id": f"{sub}_{n}", "subject": sub, "session": n,
                        "mask": (mask, msize), "t2": t2[1:], "t1": t1[1:],
                        "rest": (biggest[1], biggest[2]), "session_gap": abs(n - ses),
                        "rests": [(biggest[1], biggest[2], abs(n - ses))]})
    return out


def run_one(job: dict) -> dict:
    """Process one scan into external/arc_sessions, keeping arc_patients' own pipeline."""
    ap.DONE = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qc").mkdir(exist_ok=True)
    meta = ap.one(job)
    meta["subject"], meta["session"] = job["subject"], job["session"]
    return meta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--only-repeats", action="store_true",
                   help="only people who have more than one resting scan")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs()
    if args.only_repeats:
        counts = defaultdict(int)
        for j in all_jobs:
            counts[j["subject"]] += 1
        all_jobs = [j for j in all_jobs if counts[j["subject"]] > 1]
    todo = [j for j in all_jobs if not (OUT / f"{j['id']}.npz").exists()][: args.limit]

    people = len({j["subject"] for j in all_jobs})
    print(f"{len(all_jobs)} scans from {people} patients; {len(todo)} still to do", flush=True)

    bad = 0
    with ProcessPoolExecutor(args.workers) as ex:
        fut = {ex.submit(run_one, j): j["id"] for j in todo}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                m = f.result()
                print(i, m["subject"], m["session"], f"{m.get('minutes_clean', 0):.1f} clean min", flush=True)
            except Exception as e:  # noqa: BLE001 - note it and carry on
                bad += 1
                print(i, "FAILED", fut[f], type(e).__name__, e, flush=True)
    done = len([x for x in OUT.glob("*.npz") if ".part" not in x.name])
    print(f"done: {done} scans ready, {bad} failed", flush=True)
    return 0 if bad <= 0.2 * max(1, len(todo)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
