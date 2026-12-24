"""Real stroke patients: does left-right correlation go with KEPT language, beyond the size of the lesion?

    python scripts/arc_retention.py        # needs external/arc_fc/ (scripts/arc_patients.py)

Kept function = Western Aphasia Battery quotient (WAB-AQ, 0-100; higher = more language kept).
Decided BEFORE looking at any result:
  * MAIN test: average correlation between the LANGUAGE twin areas vs WAB-AQ, after removing lesion size, age, time since
    the stroke, head movement and scan length. Shuffle test (Freedman-Lane, 10,000 shuffles), two-sided.
  * Secondary (Holm-corrected together): all twins; movement twins (a comparison: it should matter less for language);
    language areas inside the right hemisphere.
  * Prediction: does adding these to lesion information improve prediction for people the model never saw?
  * Model check: each patient's real lesion is put into the simulation; does simulated kept language track real WAB-AQ
    better than lesion size does?
  * Left out: mainly right-sided lesions, average movement > 0.5 mm, under 3 clean minutes, fewer than 180 usable areas,
    or a poor alignment score. None of these rules use the language score.
Output: results/arc/summary.md, patients.csv (no IDs). An association is not proof of cause.
"""
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from brain_model.homotopic import N, fisher_fc, twin  # noqa: E402
from brain_model.retention import patient_pair  # noqa: E402
from brain_model.utils import load_config  # noqa: E402
from brain_model.utils.speed import full_speed  # noqa: E402

full_speed()   # also runs in every worker process, which imports this file again

OUT = ROOT / "results" / "arc"
BASES = ["configs/hcp.yaml", "configs/hcp_refined.yaml"]


def scores() -> dict:
    from fetch_open_data import S3, fetch
    f = ROOT / "external/arc_work/participants.tsv"
    if not f.exists():
        fetch(f"{S3}/ds004884/participants.tsv", f)
    out = {}
    for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
        try:
            out[r["participant_id"][4:]] = (float(r["wab_aq"]), float(r["age_at_stroke"]), float(r["wab_days"]))
        except ValueError:
            pass                                            # a missing score
    return out


def load():
    b = np.load("data/processed/hcp_brain.npz", allow_pickle=True)
    names = [str(x) for x in b["names"]]
    f = load_config("configs/hcp.yaml")["left_hemisphere"]["functions"]
    idx = lambda k: np.array([names.index("L_" + str(a)) for a in f[k]["areas"]])  # noqa: E731
    lang, move, wab = idx("language"), idx("movement"), scores()
    rows, why = [], {}
    for p in sorted((ROOT / "external/arc_fc").glob("*.npz")):
        if ".part" in p.name:
            continue
        z = np.load(p)
        m = json.loads(str(z["meta"]))
        reason = ("no language score" if m["id"] not in wab else
                  "mainly right-sided lesion" if m["lesion_left_ml"] < 0.8 * m["lesion_ml"] else
                  "too much movement" if m["mean_fd"] > 0.5 else "too little clean data" if m["minutes_clean"] < 3 else
                  "too few usable areas" if m["areas_ok"] < 180 else
                  "poor alignment" if m["qc_norm"] < 0.4 or m["qc_scan"] < 0.75 else None)
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        fc = fisher_fc(z["ts"].astype(float))
        t = twin(fc)
        R = fc[np.ix_(lang + N, lang + N)][np.triu_indices(len(lang), 1)]
        n_lang = int(np.isfinite(t[lang]).sum())
        aq, age, days = wab[m["id"]]
        rows.append({"id": m["id"], "aq": aq, "age": age, "log_days": np.log10(max(days, 1)), "lesion_ml": m["lesion_ml"],
                     "fd": m["mean_fd"], "minutes": m["minutes_clean"], "lang_twins_usable": n_lang,
                     "lang_lesion": float(z["lesion"][lang].mean()),
                     "twin_language": np.nanmean(t[lang]) if n_lang >= 4 else np.nan, "twin_all": np.nanmean(t),
                     "twin_movement": np.nanmean(t[move]) if np.isfinite(t[move]).any() else np.nan,
                     "right_language": np.nanmean(R),
                     "damage": {names[i]: round(float(v), 3) for i, v in enumerate(z["lesion"]) if v > 0.02}})
    return rows, why


COV = ("lesion_ml", "age", "log_days", "fd", "minutes")


def partial(rows, key, n=10000, cov=COV):
    """Partial correlation with WAB-AQ, a bootstrap interval and a shuffle p-value."""
    q = [r for r in rows if np.isfinite(r[key])]
    y, x = np.array([r["aq"] for r in q]), np.array([r[key] for r in q])
    Z = np.column_stack([np.ones(len(q))] + [[(np.sqrt(r[c]) if c == "lesion_ml" else r[c]) for r in q] for c in cov])
    res = lambda v, Z: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]  # noqa: E731
    rng, ey, ex = np.random.default_rng(0), res(y, Z), res(x, Z)
    r = np.corrcoef(ey, ex)[0, 1]
    H = Z @ np.linalg.pinv(Z)
    E = rng.permuted(np.tile(ey, (n, 1)), axis=1)
    E = E - E @ H
    null = (E @ ex) / np.sqrt((E ** 2).sum(1) * (ex ** 2).sum())
    b = []
    for _ in range(2000):
        i = rng.integers(0, len(q), len(q))
        b.append(np.corrcoef(res(y[i], Z[i]), res(x[i], Z[i]))[0, 1])
    return {"n": len(q), "r": float(r), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
            "p": float((np.sum(np.abs(null) >= abs(r)) + 1) / (n + 1))}


def predict(rows, cols):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, out = np.array([[r[c] for c in cols] for r in rows], float), np.array([r["aq"] for r in rows]), []
    for s in range(50):
        o = np.zeros(len(y))
        for a, b in KFold(10, shuffle=True, random_state=s).split(X):
            o[b] = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(-1, 4, 20))).fit(X[a], y[a]).predict(X[b])
        out.append(r2_score(y, o))
    return float(np.mean(out)), float(np.std(out))


def sim(job):
    i, base, damage, seed = job
    try:
        r = patient_pair(base, {"name": "real lesion", "disorder": "stroke", "damage": damage}, seed, "language")
        return i, base, r["retained"], r["retained_split"]
    except Exception as e:  # noqa: BLE001
        return i, base, None, f"{type(e).__name__}: {e}"


def main() -> int:
    from scipy.stats import spearmanr
    OUT.mkdir(parents=True, exist_ok=True)
    rows, why = load()
    if len(rows) < 30:
        print(f"only {len(rows)} usable patients so far; need 30")
        return 1
    L = ["# Real stroke patients: left-right correlation and KEPT language", "",
         f"{len(rows)} patients used (OpenNeuro ds004884). Left out: " + (", ".join(f"{v} {k}" for k, v in why.items()) or "none") + ".", "",
         "Each number is the link with the language score (WAB-AQ) after removing lesion size, age, time since stroke,",
         "head movement and scan length.", "", "| Correlation measured between | People | Link (r) | 95% interval | p |", "|---|---|---|---|---|"]
    main_t = partial(rows, "twin_language")
    L.append(f"| **Language twins (main test)** | {main_t['n']} | {main_t['r']:+.2f} | {main_t['lo']:+.2f} to {main_t['hi']:+.2f} | {main_t['p']:.4f} |")
    sec = {k: partial(rows, k) for k in ("twin_all", "twin_movement", "right_language")}
    adj, worst = {}, 0.0
    for i, k in enumerate(sorted(sec, key=lambda k: sec[k]["p"])):
        worst = max(worst, min(1.0, sec[k]["p"] * (len(sec) - i)))
        adj[k] = worst
    for k, nm in (("twin_all", "All twins"), ("twin_movement", "Movement twins (comparison)"), ("right_language", "Language areas inside the right side")):
        r = sec[k]
        L.append(f"| {nm} | {r['n']} | {r['r']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | {adj[k]:.4f} (Holm) |")
    s = partial(rows, "twin_language", cov=COV + ("lang_lesion",))
    L += ["", f"Stricter check, also removing how much of the language areas was destroyed: r = {s['r']:+.2f}, p = {s['p']:.4f}.", "",
          "## Predicting kept language for people the model never saw", "", "| Information used | R² (± over 50 random splits) |", "|---|---|"]
    base = ["lesion_ml", "lang_lesion", "age", "log_days", "fd", "minutes"]
    for nm, c in (("lesion, age, time", base), ("the same + left-right correlation", base + ["twin_language", "twin_all", "right_language"])):
        m, sd = predict(rows, c)
        L.append(f"| {nm} | {m:.3f} ± {sd:.3f} |")
    jobs = [(i, b, r["damage"], s) for i, r in enumerate(rows) if r["damage"] for b in BASES if Path(b).exists() for s in (1, 2, 3)]
    got, errs = {}, 0
    with Pool(8) as pool:
        for i, b, a, c in pool.imap_unordered(sim, jobs):
            if a is None:
                errs += 1
            else:
                got.setdefault(b, {}).setdefault(i, []).append((a, c))
    L += ["", "## Does the simulation agree with real patients?", "", "Rank correlation with the real language score (higher = better).", "",
          "| Predictor | Patients | Rank correlation | After removing lesion size |", "|---|---|---|---|"]
    aq, les = np.array([r["aq"] for r in rows]), np.array([r["lesion_ml"] for r in rows])
    L.append(f"| Lesion size alone (smaller = better) | {len(rows)} | {spearmanr(-les, aq)[0]:.2f} | |")
    ldl = np.array([r["lang_lesion"] for r in rows])
    L.append(f"| Share of language areas spared | {len(rows)} | {spearmanr(-ldl, aq)[0]:.2f} | |")
    for b, g in got.items():
        for col, nm in ((0, "connected"), (1, "split-brain control")):
            i = np.array(sorted(g))
            v = np.array([np.mean([x[col] for x in g[k]]) for k in i])
            for k, val in zip(i, v):
                rows[k][f"sim_{Path(b).stem}_{'split' if col else 'connected'}"] = float(val)
            rk = lambda a: np.argsort(np.argsort(a)).astype(float)  # noqa: E731
            Z = np.column_stack([np.ones(len(i)), rk(les[i])])
            e = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]  # noqa: E731
            L.append(f"| Simulation, {Path(b).stem}, {nm} | {len(i)} | {spearmanr(v, aq[i])[0]:.2f} | {np.corrcoef(e(rk(v)), e(rk(aq[i])))[0, 1]:+.2f} |")
    if errs:
        L.append(f"\n{errs} simulations failed.")
    L += ["", "Limits: one hospital group; the scan and the language test were often on different days; no distortion correction,",
          "so some frontal and temporal areas are less reliable; WAB-AQ measures language only. A link does not show that",
          "left-right communication CAUSES better language, and nothing here is a treatment or a cure."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    keys = [k for k in rows[0] if k not in ("id", "damage")]
    with open(OUT / "patients.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
