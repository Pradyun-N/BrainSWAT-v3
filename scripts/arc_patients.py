"""Real stroke patients (open ARC dataset, OpenNeuro ds004884): lesion per area + left-right correlation at rest.

    .venv-ants\\Scripts\\python.exe scripts/arc_patients.py             # everyone with a rest scan + lesion map (resumable)
    .venv-ants\\Scripts\\python.exe scripts/arc_patients.py --limit 1   # a check

For each person (the resting scan closest in time to the lesion map; if it has under 4 clean minutes, up to two more scans
are tried and the one with the most clean minutes is kept, a choice that never looks at the language score):
  1. T2 (where the lesion was drawn) -> T1: rigid.  T1 -> MNI2009a: affine + SyN, with the lesion left out of the
     matching so the damaged tissue does not distort the alignment.
  2. Rest scan: first 10 s dropped, head-motion corrected, aligned to T1.
  3. The Glasser atlas, lesion and tissue maps are carried INTO the scan, and each area's signal is averaged there.
     Lesioned voxels are left out of every average.
  4. Cleaning: 24 motion terms, white-matter and fluid signals, trends, 0.01-0.1 Hz band-pass. No global signal
     regression (same choice as the healthy data). Frames with movement > 0.5 mm are dropped at the end.
Writes external/arc_fc/<person>.npz (never committed). Raw scans are deleted after use.
Not done: field-map distortion correction, so frontal-base and temporal-pole areas are less reliable.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from brain_model.utils.speed import full_speed  # noqa: E402

full_speed()   # also runs in every worker process, which imports this file again

WORK, DONE = ROOT / "external" / "arc_work", ROOT / "external" / "arc_fc"
MNI = ROOT / "external/nilearn/icbm152_2009/mni_icbm152_nlin_sym_09a"
ATLAS = ROOT / "data/raw/area/HCP-MMP1_on_MNI152_ICBM2009a_nlin.nii.gz"
S3 = "https://s3.amazonaws.com/openneuro.org"


def plan() -> list[dict]:
    from fetch_open_data import s3_list
    f = WORK / "listing.json"
    if not f.exists():
        f.write_text(json.dumps(s3_list("ds004884/")))
    by = defaultdict(lambda: defaultdict(list))
    for key, size in json.loads(f.read_text()):
        m = re.search(r"sub-(\w+?)/ses-(\w+?)/", key)
        if not m or not key.endswith(".nii.gz"):
            continue
        kind = ("mask" if "desc-lesion_mask" in key else "t1" if key.endswith("_T1w.nii.gz") else
                "t2" if key.endswith("_T2w.nii.gz") else "rest" if "task-rest" in key and key.endswith("_bold.nii.gz") else None)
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
        near = lambda k: min(d[k], key=lambda x: (abs(x[0] - ses), -x[2]))  # noqa: E731
        out.append({"id": sub, "mask": (mask, msize), "t2": t2[1:], "t1": near("t1")[1:],
                    "rests": sorted(((k, s, abs(n - ses)) for n, k, s in d["rest"]), key=lambda x: (x[2], -x[1]))[:3]})
    return out


def motion_numbers(files) -> np.ndarray:
    """(time, 6): rotations (rad) and translations (mm) from the rigid transforms."""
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


def picture(sub, t1, lab_t1, les_t1, mean, lab_b, les_b):
    """A quality-check picture: atlas (blue) and lesion (red) on the T1 and on the resting scan. Stays in external/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(12, 6), facecolor="black")
    for row, (im, lab, les) in enumerate(((t1.numpy(), lab_t1, les_t1), (mean.numpy(), lab_b, les_b))):
        sp, ax_z = (t1 if row == 0 else mean), int(np.argmax(np.abs((t1 if row == 0 else mean).direction[2])))
        im, lab, les = (np.moveaxis(np.asarray(v, float), ax_z, 2) for v in (im, lab, les))
        zs = np.unique(np.nonzero(lab > 0)[2])
        for c, q in enumerate((0.25, 0.45, 0.65, 0.85)):
            k, a = zs[int(q * (len(zs) - 1))], ax[row, c]
            a.imshow(im[:, :, k].T, cmap="gray", vmax=np.percentile(im, 99.5), aspect="auto")
            for v, col in ((lab, "deepskyblue"), (les, "red")):
                if (v[:, :, k] > 0).any():
                    a.contour((v[:, :, k] > 0).T, [0.5], colors=col, linewidths=0.6)
            a.axis("off")
    (DONE / "qc").mkdir(exist_ok=True)
    fig.savefig(DONE / "qc" / f"{sub}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def one(job: dict) -> dict:
    import ants
    from nilearn.signal import clean
    from brain_model.homotopic import area_means, split_sides
    from fetch_open_data import fetch
    t0, sub = time.time(), job["id"]
    dest = DONE / f"{sub}.npz"
    if dest.exists():
        return {"id": sub, "skipped": True}
    d = WORK / sub
    d.mkdir(parents=True, exist_ok=True)
    try:
        for k in ("mask", "t2", "t1", "rest"):
            fetch(f"{S3}/{job[k][0]}", d / f"{k}.nii.gz", job[k][1])
        t_dl = time.time() - t0
        rd = lambda k: ants.image_read(str(d / f"{k}.nii.gz"))  # noqa: E731
        t1, t2, mask = ants.n4_bias_field_correction(rd("t1")), rd("t2"), rd("mask")
        mask = ants.copy_image_info(t2, mask) if mask.shape == t2.shape else mask
        mni = ants.image_read(str(MNI / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
        t2t1 = ants.registration(t1, t2, "Rigid", outprefix=str(d / "a_"))
        les_t1 = ants.apply_transforms(t1, mask, t2t1["fwdtransforms"], interpolator="nearestNeighbor")
        keep = 1 - ants.iMath(les_t1, "MD", 3)              # everything except the lesion and its rim
        # fixed = the patient, so the mask is in fixed space; fwd carries MNI things into the patient
        reg = ants.registration(t1, mni, "SyN", mask=keep, outprefix=str(d / "b_"))
        # lesion size and lesion per area, measured in standard space
        les_mni = ants.apply_transforms(mni, les_t1, reg["invtransforms"], whichtoinvert=[True, False],
                                        interpolator="nearestNeighbor").numpy() > 0.5
        a_img = ants.image_read(str(ATLAS))
        aff = np.eye(4)
        aff[:3, :3] = a_img.direction @ np.diag(a_img.spacing)
        aff[:3, 3] = a_img.origin
        aff[0] *= -1                                        # ITK counts x the other way round (LPS -> RAS)
        sided = split_sides(a_img.numpy(), aff, gap=0.0)
        load = np.array([les_mni[sided == i].mean() for i in range(1, 361)])
        x = np.arange(les_mni.shape[0]) * aff[0, 0] + aff[0, 3]
        vol = float(les_mni.sum()) / 1000                   # 1 mm voxels -> ml
        vol_left = float(les_mni[x < 0].sum()) / 1000

        bold = rd("rest")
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
        # MNI -> T1 -> scan
        chain = [b2t["fwdtransforms"][0]] + reg["fwdtransforms"]
        inv = [True] + [False] * len(reg["fwdtransforms"])
        into = lambda im, how: ants.apply_transforms(mean, im, chain, whichtoinvert=inv, interpolator=how).numpy()  # noqa: E731
        s_img = ants.from_numpy(split_sides(a_img.numpy(), aff, gap=3.0).astype("float32"), a_img.origin, a_img.spacing,
                                a_img.direction)
        lab = into(s_img, "nearestNeighbor").round().astype(int)
        les_b = ants.apply_transforms(mean, les_t1, b2t["fwdtransforms"], whichtoinvert=[True],
                                      interpolator="linear").numpy() > 0.1
        full = (np.bincount(lab[lab > 0], minlength=361)[1:]).astype(float)
        lab[les_b] = 0
        ts, count = area_means(fixed, lab)
        tissue = {}
        for k in ("wm", "csf"):
            m = (into(ants.image_read(str(MNI / f"mni_icbm152_{k}_tal_nlin_sym_09a.nii.gz")), "linear") > 0.95) & ~les_b
            tissue[k] = fixed[m].mean(0) if m.sum() > 20 else np.zeros(fixed.shape[-1])
        nuis = np.column_stack([mot, mot ** 2, np.diff(mot, axis=0, prepend=mot[:1]),
                                np.diff(mot, axis=0, prepend=mot[:1]) ** 2, tissue["wm"], tissue["csf"]])
        nuis = nuis[:, nuis.std(0) > 0]
        good = np.isfinite(ts[0]) & (count >= 0.5 * full)   # at least half of the area survived and was scanned
        out = np.full(ts.shape, np.nan)
        out[:, good] = clean(ts[:, good], confounds=nuis, detrend=True, standardize=None, low_pass=0.1,
                             high_pass=0.01, t_r=tr)
        ok = fd <= 0.5
        warped = ants.apply_transforms(t1, mni, reg["fwdtransforms"]).numpy()
        br = ants.image_read(str(MNI / "mni_icbm152_t1_tal_nlin_sym_09a_mask.nii"
                                 if (MNI / "mni_icbm152_t1_tal_nlin_sym_09a_mask.nii").exists()
                                 else MNI / "mni_icbm152_t1_tal_nlin_sym_09a_mask.nii.gz"))
        # match of the two T1 images inside the brain, away from the lesion
        inside = (ants.apply_transforms(t1, br, reg["fwdtransforms"], interpolator="nearestNeighbor").numpy() > 0.5) & (keep.numpy() > 0)
        qc_norm = float(np.corrcoef(warped[inside], t1.numpy()[inside])[0, 1])
        picture(sub, t1, ants.apply_transforms(t1, s_img, reg["fwdtransforms"], interpolator="nearestNeighbor").numpy(),
                les_t1.numpy(), mean, lab, les_b)
        brain_b, scan_b = into(br, "nearestNeighbor") > 0.5, ants.get_mask(mean).numpy() > 0
        qc_scan = float(2 * (brain_b & scan_b).sum() / (brain_b.sum() + scan_b.sum()))
        meta = {"id": sub, "tr": tr, "frames": int(ok.sum()), "minutes_clean": float(ok.sum() * tr / 60),
                "mean_fd": float(fd.mean()), "lesion_ml": vol, "lesion_left_ml": vol_left, "qc_norm": qc_norm,
                "qc_scan": qc_scan, "areas_ok": int(good.sum()), "session_gap": job["session_gap"],
                "minutes": round((time.time() - t0) / 60, 1), "minutes_download": round(t_dl / 60, 1)}
        part = DONE / f"{sub}.part.npz"
        np.savez_compressed(part, ts=out[ok].astype(np.float32), lesion=load.astype(np.float32), meta=json.dumps(meta))
        part.replace(dest)
        return meta
    finally:
        shutil.rmtree(d, ignore_errors=True)


def person(job: dict) -> dict:
    dest, best = DONE / f"{job['id']}.npz", None
    if dest.exists():
        return {"id": job["id"], "skipped": True}
    hold, err = DONE / f"{job['id']}.best.part.npz", None
    for key, size, gap in job["rests"]:
        try:
            m = one({**job, "rest": (key, size), "session_gap": gap})
        except Exception as e:  # noqa: BLE001 - a broken scan: try the next one
            err = e
            continue
        if best is None or m["minutes_clean"] > best["minutes_clean"]:
            best = m
            dest.replace(hold)
        else:
            dest.unlink()
        if best["minutes_clean"] >= 4:
            break
    if best is None:
        raise err
    hold.replace(dest)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    for p in (WORK, DONE):
        p.mkdir(parents=True, exist_ok=True)
    jobs = plan()[: args.limit]
    print(f"{len(jobs)} patients with a rest scan and a lesion map", flush=True)
    bad = 0
    with ProcessPoolExecutor(args.workers) as ex:
        fut = {ex.submit(person, j): j["id"] for j in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                print(i, f.result(), flush=True)
            except Exception as e:  # noqa: BLE001 - record it and go on
                bad += 1
                print(i, "FAILED", fut[f], type(e).__name__, e, flush=True)
    print(f"done: {len([p for p in DONE.glob('*.npz') if '.part' not in p.name])} patients ready, {bad} failed", flush=True)
    return 0 if bad <= 0.15 * len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
