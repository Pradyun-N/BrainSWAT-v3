"""Left-right correlation of every brain area in ~476 real healthy people (open ABIDE scans, no login).

    python scripts/healthy_homotopic.py             # download + measure (resumable)
    python scripts/healthy_homotopic.py --limit 6   # a check

Data: the CONTROL participants of ABIDE I, preprocessed by the Preprocessed Connectomes Project (C-PAC pipeline,
band-pass filtered, NO global signal regression: that step shifts correlations). People with mean head movement
(framewise displacement) of 0.2 mm or more are left out. Each scan is downloaded, reduced to 360 area signals
(external/abide/ts/, never committed) and deleted.
Output: results/homotopic/healthy.csv + healthy_fc.npz (group matrices, one per scanning site) + healthy.md
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from brain_model.homotopic import N, area_means, bootstrap_mean, fisher_fc, split_sides, twin  # noqa: E402

BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
EXT, OUT = ROOT / "external" / "abide", ROOT / "results" / "homotopic"
ATLAS = ROOT / "data/raw/area/HCP-MMP1_on_MNI152_ICBM2009a_nlin.nii.gz"


def people() -> list[dict]:
    from fetch_open_data import fetch
    f = EXT / "phenotypes.csv"
    if not f.exists():
        fetch(BASE + "Phenotypic_V1_0b_preprocessed1.csv", f)
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    return [r for r in rows if r["DX_GROUP"] == "2" and r["FILE_ID"] != "no_filename"
            and 0 < float(r["func_mean_fd"] or 9) < 0.2]


def one(fid: str) -> str:
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from fetch_open_data import fetch
    dest = EXT / "ts" / f"{fid}.npz"
    if dest.exists():
        return fid
    tmp = EXT / "tmp" / f"{fid}.nii.gz"
    tmp.unlink(missing_ok=True)                             # a piece left by an interrupted run
    fetch(f"{BASE}Outputs/cpac/filt_noglobal/func_preproc/{fid}_func_preproc.nii.gz", tmp, tries=4)
    try:
        img = nib.load(tmp)
        data = np.asarray(img.dataobj, dtype=np.float32)
        a = nib.load(ATLAS)
        a = nib.Nifti1Image(np.asarray(a.dataobj).round().astype(np.int16), a.affine)
        lab = np.asarray(resample_from_to(a, (img.shape[:3], img.affine), order=0).dataobj)
        ts, count = area_means(data, split_sides(lab, img.affine))
        part = dest.with_name(f"{fid}.part.npz")
        np.savez_compressed(part, ts=ts.astype(np.float32), count=count)
        part.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return fid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for d in (EXT / "ts", EXT / "tmp", OUT):
        d.mkdir(parents=True, exist_ok=True)
    ppl = people()[: args.limit]
    print(f"{len(ppl)} healthy people with low head movement", flush=True)
    failed = []
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(one, r["FILE_ID"]): r["FILE_ID"] for r in ppl}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                j.result()
            except Exception as e:  # noqa: BLE001 - record it and go on
                failed.append(jobs[j])
                print("failed", jobs[j], type(e).__name__, e, flush=True)
            if i % 10 == 0:
                print(f"  {i}/{len(ppl)}", flush=True)
    summarise(ppl, failed, out=OUT if not args.limit else OUT / "check")
    return 0 if len(failed) <= 0.05 * len(ppl) else 1


def summarise(ppl, failed, out):
    out.mkdir(parents=True, exist_ok=True)
    fcs, sites, ages = [], [], []
    for r in ppl:
        f = EXT / "ts" / f"{r['FILE_ID']}.npz"
        if f.exists():
            ts = np.load(f)["ts"].astype(float)
            if np.isfinite(ts[0]).mean() >= 0.9:           # most of the cortex was scanned
                fcs.append(fisher_fc(ts).astype(np.float32))
                sites.append(r["SITE_ID"])
                ages.append(float(r["AGE_AT_SCAN"]))
    fcs, sites, ages = np.stack(fcs), np.array(sites), np.array(ages)
    t = twin(fcs)
    m, lo, hi = bootstrap_mean(t)
    b = np.load("data/processed/hcp_brain.npz", allow_pickle=True)
    names = [str(x)[2:] for x in b["names"][:N]]
    hcp, fibre = twin(b["fc"]), np.diag(b["sc_left_right"])
    adult = ages >= 18
    ma = np.nanmean(t[adult], 0) if adult.any() else np.full(N, np.nan)
    with open(out / "healthy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["area", "r", "r_low", "r_high", "people", "r_adults_only", "r_hcp", "fibre_strength"])
        for i, nm in enumerate(names):
            w.writerow([nm, *(round(float(np.tanh(v)), 3) for v in (m[i], lo[i], hi[i])), int(np.isfinite(t[:, i]).sum()),
                        round(float(np.tanh(ma[i])), 3), round(float(np.tanh(hcp[i])), 3), round(float(fibre[i]), 3)])
    us = sorted(set(sites))
    site_fc = np.stack([np.nanmean(fcs[sites == s], 0) for s in us])
    np.savez_compressed(out / "healthy_fc.npz", fc=np.nanmean(fcs, 0), site_fc=site_fc, sites=us,
                        site_n=[int((sites == s).sum()) for s in us])
    # does the pattern repeat in sites that were not used to make it?
    rng, reps = np.random.default_rng(0), []
    for _ in range(200):
        p = rng.permutation(len(us))
        a, c = p[: len(us) // 2], p[len(us) // 2:]
        if len(a) and len(c):
            x, y = np.nanmean(twin(site_fc[a]), 0), np.nanmean(twin(site_fc[c]), 0)
            ok = np.isfinite(x) & np.isfinite(y)
            reps.append(np.corrcoef(x[ok], y[ok])[0, 1])
    ok = np.isfinite(m)
    off = ~np.eye(N, dtype=bool)
    lr = np.nanmean(fcs, 0)[:N, N:]
    order = [i for i in np.argsort(-m) if ok[i]]
    s = {"people": len(fcs), "sites": len(us), "failed": len(failed), "adults": int(adult.sum()),
         "mean_twin_r": float(np.tanh(np.nanmean(m))), "mean_other_left_right_r": float(np.tanh(np.nanmean(lr[off]))),
         "split_site_repeatability": float(np.mean(reps)) if reps else None,
         "agreement_with_hcp": float(np.corrcoef(m[ok], hcp[ok])[0, 1]),
         "agreement_with_fibres": float(np.corrcoef(m[ok], fibre[ok])[0, 1])}
    (out / "healthy.json").write_text(json.dumps(s, indent=1))
    txt = ["# Left-right correlation in healthy people (ABIDE controls)", "",
           f"{s['people']} people, {s['sites']} sites ({s['adults']} adults). {len(failed)} scans failed.", "",
           "| Measure | Value |", "|---|---|",
           f"| Average correlation between twin areas | r = {s['mean_twin_r']:.3f} |",
           f"| Average correlation between non-matching left-right areas | r = {s['mean_other_left_right_r']:.3f} |",
           f"| Pattern repeats between separate halves of the sites | r = {s['split_site_repeatability']} |",
           f"| Agreement with the HCP group pattern | r = {s['agreement_with_hcp']:.3f} |",
           f"| Agreement with measured fibre strength | r = {s['agreement_with_fibres']:.3f} |", "",
           "Strongest twins: " + ", ".join(f"{names[i]} ({np.tanh(m[i]):.2f})" for i in order[:10]), "",
           "Weakest twins: " + ", ".join(f"{names[i]} ({np.tanh(m[i]):.2f})" for i in order[-10:]), "",
           "Limits: correlation is not proof of a direct connection. Many participants are children or teenagers",
           "(see the adults-only column). The atlas is a group map, so borders are approximate for each person.",
           "Areas near the midline can look too correlated; voxels within 3 mm of it were removed."]
    (out / "healthy.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt[:16]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
