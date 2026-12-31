"""Motor neurone disease (open OpenNeuro ds005874): left-right correlation at rest, per person.

    .venv-ants\\Scripts\\python.exe scripts/mnd_patients.py              # one session each, resumable
    .venv-ants\\Scripts\\python.exe scripts/mnd_patients.py --limit 1    # a check first
    .venv-ants\\Scripts\\python.exe scripts/mnd_patients.py --all-sessions

36 people with motor neurone disease (32 of them ALS) and 23 controls, each scanned twice. The scans are
already in external/mnd (scripts/fetch_reference.py). This turns each resting scan into the 360 Glasser
area signals, the same form as the stroke and healthy cohorts, so the same reference bands and the same
overlay work for category A's motor-neurone arm.

For each scan, following scripts/arc_patients.py so the cohorts are treated alike:
  1. T1 bias-corrected; MNI2009a -> T1 by affine + SyN. There is no lesion here, so nothing is masked out.
  2. Resting scan: first 10 s dropped, head-motion corrected, aligned to the T1.
  3. The Glasser atlas is carried INTO the scan and each area's signal averaged there.
  4. Cleaning: 24 motion terms, white-matter and fluid signals, trends, 0.01-0.1 Hz band-pass. No global
     signal regression (the same choice as the healthy and stroke data). Frames moving more than 0.5 mm
     are dropped at the end.
Writes external/mnd_fc/<person>_<session>.npz (never committed). The downloaded scans are left alone.

The dataset records Case or Control and nothing else about severity: there is no ALSFRS-R score, so this
cohort can say whether a brain looks like the disease, not how far along it is.
Not done: field-map distortion correction, so frontal-base and temporal-pole areas are less reliable.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from brain_model.utils.speed import full_speed  # noqa: E402

full_speed()

# The cohorts this script can turn into 360-area signals. They are all BIDS folders of resting scans
# with a group column in participants.tsv, so one pipeline serves them all and treats them alike.
COHORTS = {
    "mnd": {"root": "external/mnd", "out": "external/mnd_fc", "group": "group",
            "note": "ds005874: 36 motor neurone disease, 23 controls, two sessions each"},
    "mind": {"root": "external/mind", "out": "external/mind_fc", "group": "group",
             "note": "ds007857: 237 cognitively normal older adults, 52 MCI, 1 dementia, with MoCA scores",
             "extra": ("moca", "age", "sex", "scanner_upgrade")},
}
DS = ROOT / "external" / "mnd"
WORK, DONE = ROOT / "external" / "mnd_work", ROOT / "external" / "mnd_fc"
MNI = ROOT / "external/nilearn/icbm152_2009/mni_icbm152_nlin_sym_09a"
ATLAS = ROOT / "data/raw/area/HCP-MMP1_on_MNI152_ICBM2009a_nlin.nii.gz"


def people_table(root: Path) -> dict[str, dict]:
    """Everything participants.tsv says about each person, so the group and any score travel together."""
    path = root / "participants.tsv"
    if not path.exists():
        return {}
    return {r["participant_id"]: r for r in csv.DictReader(path.open(newline=""), delimiter="\t")}


def motion_numbers(files) -> np.ndarray:
    """(time, 6): rotations (rad) and translations (mm) from the rigid transforms, as in arc_patients.py."""
    import ants
    p = []
    for f in files:
        t = ants.read_transform(f[0] if isinstance(f, (list, tuple)) else f)
        q = np.asarray(t.parameters)
        if len(q) == 6:
            p.append(q)
        else:                                               # a 3 x 3 matrix + translation
            R = q[:9].reshape(3, 3)
            p.append(np.r_[np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)),
                           np.arctan2(R[1, 0], R[0, 0]), q[9:12]])
    return np.array(p)


def plan(cohort: str, all_sessions: bool) -> list[dict]:
    """One job per resting scan, with the T1 of the same session (or another session's, if missing).

    Works whether the folder has sessions (sub-01/ses-01/func/...) or not (sub-01/func/...).
    """
    spec = COHORTS[cohort]
    root, out = ROOT / spec["root"], ROOT / spec["out"]
    who = people_table(root)
    jobs = []
    for sub in sorted(p.name for p in root.glob("sub-*") if p.is_dir()):
        t1s = sorted(list((root / sub).glob("ses-*/anat/*_T1w.nii.gz"))
                     or (root / sub).glob("anat/*_T1w.nii.gz"))
        if not t1s:
            continue
        rests = sorted(list((root / sub).glob("ses-*/func/*task-rest*_bold.nii.gz"))
                       or (root / sub).glob("func/*task-rest*_bold.nii.gz"))
        for rest in rests:
            ses = rest.parent.parent.name if rest.parent.parent.name != sub else "ses-only"
            same = [t for t in t1s if t.parent.parent.name == ses]
            row = who.get(sub, {})
            jobs.append({"id": f"{sub}_{ses}" if ses != "ses-only" else sub, "sub": sub, "ses": ses,
                         "rest": rest, "t1": (same or t1s)[0],
                         "group": str(row.get(spec["group"], "")),
                         "extra": {k: row.get(k, "") for k in spec.get("extra", ())},
                         "out": str(out), "work": str(ROOT / (spec["out"] + "_work")),
                         # with no session folders there is only one visit, so the anatomy is its own
                         "t1_same_session": bool(same) or ses == "ses-only"})
            if not all_sessions:
                break
    return jobs


def one(job: dict) -> dict:
    import ants
    from nilearn.signal import clean

    from brain_model.homotopic import area_means, split_sides
    t0, name = time.time(), job["id"]
    out_dir, work_dir = Path(job.get("out", DONE)), Path(job.get("work", WORK))
    dest = out_dir / f"{name}.npz"
    if dest.exists():
        return {"id": name, "skipped": True}
    d = work_dir / name
    d.mkdir(parents=True, exist_ok=True)
    try:
        t1 = ants.n4_bias_field_correction(ants.image_read(str(job["t1"])))
        mni = ants.image_read(str(MNI / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
        # fixed = the person, so the forward transforms carry MNI things into their brain
        reg = ants.registration(t1, mni, "SyN", outprefix=str(d / "b_"))

        a_img = ants.image_read(str(ATLAS))
        aff = np.eye(4)
        aff[:3, :3] = a_img.direction @ np.diag(a_img.spacing)
        aff[:3, 3] = a_img.origin
        aff[0] *= -1                                   # ITK counts x the other way round (LPS -> RAS)

        bold = ants.image_read(str(job["rest"]))
        tr = float(bold.spacing[3])
        tr = tr / 1000 if tr > 50 else tr
        drop = int(np.ceil(10 / tr))
        arr = bold.numpy()[..., drop:]
        ref = ants.from_numpy(arr[..., :20].mean(-1), bold.origin[:3], bold.spacing[:3], bold.direction[:3, :3])
        mats, fixed = [], np.empty_like(arr)
        for i in range(arr.shape[-1]):
            v = ants.from_numpy(arr[..., i], ref.origin, ref.spacing, ref.direction)
            r = ants.registration(ref, v, "BOLDRigid", outprefix=str(d / f"m{i}_"))
            fixed[..., i] = r["warpedmovout"].numpy()
            mats.append(r["fwdtransforms"][0])
        mot = motion_numbers(mats)
        for i in range(arr.shape[-1]):
            for f in d.glob(f"m{i}_*"):
                f.unlink()
        dm = np.abs(np.diff(mot, axis=0, prepend=mot[:1]))
        fd = dm[:, :3].sum(1) * 50 + dm[:, 3:].sum(1)
        mean = ants.from_numpy(fixed.mean(-1), ref.origin, ref.spacing, ref.direction)
        b2t = ants.registration(t1, mean, "Rigid", aff_metric="mattes", outprefix=str(d / "c_"))
        chain = [b2t["fwdtransforms"][0]] + reg["fwdtransforms"]
        inv = [True] + [False] * len(reg["fwdtransforms"])
        into = lambda im, how: ants.apply_transforms(mean, im, chain, whichtoinvert=inv,  # noqa: E731
                                                     interpolator=how).numpy()
        s_img = ants.from_numpy(split_sides(a_img.numpy(), aff, gap=3.0).astype("float32"),
                                a_img.origin, a_img.spacing, a_img.direction)
        lab = into(s_img, "nearestNeighbor").round().astype(int)
        full = (np.bincount(lab[lab > 0], minlength=361)[1:]).astype(float)
        ts, count = area_means(fixed, lab)
        tissue = {}
        for k in ("wm", "csf"):
            m = into(ants.image_read(str(MNI / f"mni_icbm152_{k}_tal_nlin_sym_09a.nii.gz")), "linear") > 0.95
            tissue[k] = fixed[m].mean(0) if m.sum() > 20 else np.zeros(fixed.shape[-1])
        nuis = np.column_stack([mot, mot ** 2, np.diff(mot, axis=0, prepend=mot[:1]),
                                np.diff(mot, axis=0, prepend=mot[:1]) ** 2, tissue["wm"], tissue["csf"]])
        nuis = nuis[:, nuis.std(0) > 0]
        good = np.isfinite(ts[0]) & (count >= 0.5 * full)
        out = np.full(ts.shape, np.nan)
        out[:, good] = clean(ts[:, good], confounds=nuis, detrend=True, standardize=None,
                             low_pass=0.1, high_pass=0.01, t_r=tr)
        ok = fd <= 0.5
        warped = ants.apply_transforms(t1, mni, reg["fwdtransforms"]).numpy()
        mask_file = MNI / "mni_icbm152_t1_tal_nlin_sym_09a_mask.nii"
        br = ants.image_read(str(mask_file if mask_file.exists() else str(mask_file) + ".gz"))
        inside = ants.apply_transforms(t1, br, reg["fwdtransforms"],
                                       interpolator="nearestNeighbor").numpy() > 0.5
        qc_norm = float(np.corrcoef(warped[inside], t1.numpy()[inside])[0, 1])
        brain_b, scan_b = into(br, "nearestNeighbor") > 0.5, ants.get_mask(mean).numpy() > 0
        qc_scan = float(2 * (brain_b & scan_b).sum() / (brain_b.sum() + scan_b.sum()))
        meta = {"id": name, "sub": job["sub"], "ses": job["ses"], "group": job["group"],
                "t1_same_session": job["t1_same_session"], "tr": tr, "frames": int(ok.sum()),
                "minutes_clean": float(ok.sum() * tr / 60), "mean_fd": float(fd.mean()),
                "qc_norm": qc_norm, "qc_scan": qc_scan, "areas_ok": int(good.sum()),
                **{k: v for k, v in job.get("extra", {}).items()},
                "minutes": round((time.time() - t0) / 60, 1)}
        out_dir.mkdir(parents=True, exist_ok=True)
        part = out_dir / f"{name}.part.npz"
        np.savez_compressed(part, ts=out[ok].astype(np.float32), meta=json.dumps(meta))
        part.replace(dest)
        return meta
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="mnd", choices=sorted(COHORTS),
                    help="which downloaded cohort to turn into area signals")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=2,
                    help="keep this low while another scan job is running")
    ap.add_argument("--all-sessions", action="store_true", help="both visits, not just the first")
    ap.add_argument("--groups", nargs="*", default=None,
                    help="only these groups from participants.tsv, e.g. --groups MCI CN")
    args = ap.parse_args()
    spec = COHORTS[args.cohort]
    out = ROOT / spec["out"]
    (ROOT / (spec["out"] + "_work")).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in plan(args.cohort, args.all_sessions) if not (out / f"{j['id']}.npz").exists()]
    if args.groups:
        want = {g.lower() for g in args.groups}
        jobs = [j for j in jobs if j["group"].lower() in want]
    if args.limit:
        jobs = jobs[:args.limit]
    counts = {}
    for j in jobs:
        counts[j["group"] or "(none)"] = counts.get(j["group"] or "(none)", 0) + 1
    print(f"{spec['note']}\n{len(jobs)} scans to do (" +
          ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) +
          f"), {args.workers} at a time", flush=True)
    done = 0
    if args.workers <= 1:
        for j in jobs:
            try:
                m = one(j)
                done += 1
                print(f"{done}/{len(jobs)} {m['id']} {m.get('minutes_clean', 0):.1f} clean min "
                      f"[{m.get('minutes', 0)} min]", flush=True)
            except Exception as exc:                      # noqa: BLE001 - a broken scan must not stop the run
                print(f"{j['id']} failed: {type(exc).__name__}: {exc}", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(one, j): j for j in jobs}
            for f in as_completed(futures):
                j = futures[f]
                try:
                    m = f.result()
                    done += 1
                    print(f"{done}/{len(jobs)} {m['id']} {m.get('minutes_clean', 0):.1f} clean min "
                          f"[{m.get('minutes', 0)} min]", flush=True)
                except Exception as exc:                  # noqa: BLE001
                    print(f"{j['id']} failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"finished: {len(list(out.glob('*.npz')))} scans in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
