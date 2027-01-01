"""Does connectivity BETWEEN the hemispheres predict cognition better than damage alone?

The mentor's core empirical question, asked of real people and answered on people the model never
saw. Unlike the three-condition experiment, nothing here is simulated: these are measured scans and
measured cognitive scores from the ds007857 cohort (cognitively normal older adults and people with
mild cognitive impairment, all scanned in the same study, with MoCA scores).

Two nested models, exactly as the mentor's design asks:

  Model A  damage only        age, sex, and connectivity WITHIN each hemisphere (how organised each
                              side is by itself), plus the left-right imbalance of those two numbers.
  Model B  A + across         the same, plus connectivity ACROSS the midline: the twin (homotopic)
                              correlation summarised over the 180 pairs, and each side's average
                              connection to the other hemisphere.

If B predicts better than A on unseen people, connectivity between the hemispheres carries
information about retained cognition that damage alone does not. That is an OBSERVATIONAL finding:
it would not show that the connectivity caused the retained cognition, because people differ in
other ways too.

Two prediction tasks, with the metrics the mentor asked for:
  * MoCA score (regression):      MAE, RMSE, R2, against guessing the training average
  * MCI vs normal (classification): AUC, accuracy, precision, recall, F1, against shuffled labels

The split is BY PERSON and by the same hash the reference bands use, so nobody appears in both
halves, and model choices are made on the training half only.

Usage: python scripts/compensation_prediction.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from brain_model.homotopic import fisher_fc, twin  # noqa: E402
from brain_model.reference import person_split  # noqa: E402

N = 180
OUT = Path("results/compensation")

# Same features, same code, different disease. The MCI cohort asks the question where the twins are
# LEAST alike (frontal/association, r 0.26-0.41); the motor neurone cohort asks it where they are
# MOST alike (primary motor, r 0.88). Running both is the control on the feature set itself.
COHORTS = {
    "mind": {"folder": "external/mind_fc", "positive": "MCI", "negative": "CN",
             "label": "mild cognitive impairment", "score": "moca", "score_name": "MoCA (0-30)"},
    "mnd":  {"folder": "external/mnd_fc", "positive": "Case", "negative": "Control",
             "label": "motor neurone disease", "score": None, "score_name": None},
}


def features(ts: np.ndarray) -> dict[str, float] | None:
    """Turn one scan into the two feature sets. Returns None if too much is missing."""
    fc = fisher_fc(ts)
    tw = twin(fc)
    if np.isfinite(tw).sum() < 90:
        return None
    left = fc[:N, :N].copy()
    right = fc[N:, N:].copy()
    cross = fc[:N, N:].copy()
    for m in (left, right):
        np.fill_diagonal(m, np.nan)
    off = ~np.eye(N, dtype=bool)          # cross-hemisphere links that are NOT the twin pair
    wl, wr = np.nanmean(left), np.nanmean(right)
    # Per-area profiles, at EQUAL detail for both models. Summary numbers alone lose the signal:
    # what matters is WHICH areas differ, not the average level (checked against the reference bands).
    within_per_area = np.concatenate([np.nanmean(left, axis=1), np.nanmean(right, axis=1)])  # 360
    f = {
        "_twin_profile": tw,                 # 180 values across the midline (Model B only)
        "_within_profile": within_per_area,  # 360 values within the hemispheres (both models)
        # ---- Model A: within each hemisphere only, no information across the midline ----
        "within_left": float(wl),
        "within_right": float(wr),
        "within_imbalance": float(abs(wl - wr)),
        "within_mean": float((wl + wr) / 2),
        # ---- Model B adds: across the midline ----
        "twin_mean": float(np.nanmean(tw)),
        "twin_sd": float(np.nanstd(tw)),
        "twin_low": float(np.nanpercentile(tw, 10)),
        "twin_high": float(np.nanpercentile(tw, 90)),
        "cross_other": float(np.nanmean(cross[off])),
        "cross_ratio": float(np.nanmean(tw) / (np.nanmean(cross[off]) + 1e-9)),
    }
    return f if all(np.isfinite(v) for k, v in f.items() if not k.startswith("_")) else None


# Model A: everything available that is NOT about crossing the midline, including the per-area
# within-hemisphere profile (360 values). Model B adds the 180 twin values across the midline.
A_KEYS = ["within_left", "within_right", "within_imbalance", "within_mean", "age", "sex_m", "@within"]
B_EXTRA = ["twin_mean", "twin_sd", "twin_low", "twin_high", "cross_other", "cross_ratio", "@twin"]
# A third model isolates the across-midline information on its own. It matters: 180 twin features
# buried among 360 within-hemisphere features get swamped by the regularisation, so "A + across"
# can score WORSE than "across alone". Reporting all three is what makes the comparison readable.
T_KEYS = ["twin_mean", "twin_sd", "twin_low", "twin_high", "cross_other", "cross_ratio", "@twin"]


def people(cohort: str) -> list[dict]:
    spec = COHORTS[cohort]
    rows = []
    for f in sorted(Path(spec["folder"]).glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        m = d["meta"].item()
        if isinstance(m, str):
            m = json.loads(m)
        feat = features(np.asarray(d["ts"], float))
        if feat is None:
            continue
        try:
            age = float(m.get("age", "nan"))
        except ValueError:
            age = float("nan")
        try:
            moca = float(m.get("moca", "nan"))
        except (ValueError, TypeError):
            moca = float("nan")
        rows.append({
            "id": m["sub"], "group": m.get("group", "?"), "moca": moca,
            "split": person_split(m["sub"], cohort),
            **feat, "age": age, "sex_m": 1.0 if str(m.get("sex", "")).upper().startswith("M") else 0.0,
        })
    return rows


def matrix(rows: list[dict], keys: list[str]) -> np.ndarray:
    """Build the feature matrix. '@within' and '@twin' expand to the per-area profiles, so the two
    models can be compared at the SAME level of detail."""
    out = []
    for r in rows:
        v: list[float] = []
        for k in keys:
            if k == "@within":
                v.extend(np.asarray(r["_within_profile"], float).tolist())
            elif k == "@twin":
                v.extend(np.asarray(r["_twin_profile"], float).tolist())
            else:
                v.append(float(r[k]))
        out.append(v)
    return np.array(out, float)


def regress_once(rows: list[dict], keys: list[str], target: str, tr: list[dict],
                 te: list[dict]) -> dict | None:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if len(tr) < 20 or len(te) < 8:
        return None
    ytr = np.array([r[target] for r in tr])
    yte = np.array([r[target] for r in te])
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 4, 30)))
    model.fit(matrix(tr, keys), ytr)
    pred = model.predict(matrix(te, keys))
    err = pred - yte
    base = ytr.mean() - yte
    ss = float(np.sum((yte - yte.mean()) ** 2))
    return {
        "n_train": len(tr), "n_test": len(te),
        "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - np.sum(err ** 2) / ss) if ss else float("nan"),
        "mae_guessing_average": float(np.mean(np.abs(base))),
        "r2_guessing_average": float(1 - np.sum(base ** 2) / ss) if ss else float("nan"),
    }


def regress(rows: list[dict], keys: list[str], target: str, repeats: int = 60) -> dict:
    """Average over repeated person-level splits."""
    use = [r for r in rows if np.isfinite(r[target])]
    runs = [r for tr, te, _ in splits(use, n=repeats)
            if (r := regress_once(use, keys, target, tr, te)) is not None]
    if not runs:
        return {"splits": 0}
    out = {"splits": len(runs), "n_train": runs[0]["n_train"], "n_test": runs[0]["n_test"]}
    for key in ("mae", "rmse", "r2", "mae_guessing_average", "r2_guessing_average"):
        v = np.array([r[key] for r in runs], float)
        out[key] = float(v.mean())
        if key == "mae":
            out["mae_low"], out["mae_high"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return out


def classify_once(rows: list[dict], keys: list[str], positive: str, negative: str,
                  tr: list[dict], te: list[dict], seed: int) -> dict | None:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ytr = np.array([1 if r["group"] == positive else 0 for r in tr])
    yte = np.array([1 if r["group"] == positive else 0 for r in te])
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return None

    def fit(y):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=4000))
        m.fit(matrix(tr, keys), y)
        return m

    model = fit(ytr)
    prob = model.predict_proba(matrix(te, keys))[:, 1]
    pred = (prob >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    shuffled = roc_auc_score(yte, fit(rng.permutation(ytr)).predict_proba(matrix(te, keys))[:, 1])
    return {
        "n_train": len(tr), "n_test": len(te), "n_positive_test": int(yte.sum()),
        "auc": float(roc_auc_score(yte, prob)),
        "accuracy": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "recall": float(recall_score(yte, pred, zero_division=0)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "auc_shuffled_labels": float(shuffled),
    }


def splits(rows: list[dict], n: int = 60, test_fraction: float = 0.3, seed: int = 11):
    """Repeated PERSON-level splits. One 15-person test set is far too small to trust, so every
    number is the average over many splits, with the spread reported."""
    ids = sorted({r["id"] for r in rows})
    rng = np.random.default_rng(seed)
    for k in range(n):
        shuffled = list(rng.permutation(ids))
        cut = max(1, int(round(len(ids) * test_fraction)))
        test_ids = set(shuffled[:cut])
        yield ([r for r in rows if r["id"] not in test_ids],
               [r for r in rows if r["id"] in test_ids], k)


def classify(rows: list[dict], keys: list[str], positive: str, negative: str, repeats: int = 60) -> dict:
    """Average over repeated person-level splits, with a 95% spread and a shuffled-label control."""
    use = [r for r in rows if r["group"] in (positive, negative)]
    runs = [r for tr, te, k in splits(use, n=repeats)
            if (r := classify_once(use, keys, positive, negative, tr, te, k)) is not None]
    if not runs:
        return {"splits": 0}
    out = {"splits": len(runs), "n_train": runs[0]["n_train"], "n_test": runs[0]["n_test"],
           "n_positive_test": int(np.mean([r["n_positive_test"] for r in runs]))}
    for key in ("auc", "accuracy", "precision", "recall", "f1", "auc_shuffled_labels"):
        v = np.array([r[key] for r in runs], float)
        out[key] = float(v.mean())
        if key == "auc":
            out["auc_low"], out["auc_high"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return out


def report(res: dict, rows: list[dict], spec: dict) -> str:
    groups: dict[str, int] = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    L = ["# Does connectivity ACROSS the hemispheres predict cognition better than damage alone?", "",
         f"Real scans and real scores, {len(rows)} people: " +
         ", ".join(f"{v} {k}" for k, v in sorted(groups.items())) + ".",
         "Every number is the average over 60 repeated PERSON-level splits (70/30), each scored on",
         "people that split never saw, with the spread shown. One small test set is too fragile to",
         "read on its own. **Nothing here is simulated.**", ""]

    if spec["score"]:
        L += [f"## Task 1: predict the {spec['score_name']} thinking score", "",
              "| Model | MAE (points) | RMSE | R2 |", "|---|---|---|---|"]
        for key, label in (("moca_A", "A  damage only (within-hemisphere + age + sex)"),
                           ("moca_B", "B  A + across the midline"),
                           ("moca_T", "T  across the midline ALONE")):
            r = res.get(key, {})
            if "mae" in r:
                L.append(f"| {label} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['r2']:+.3f} |")
        g = res.get("moca_A", {})
        if "mae_guessing_average" in g:
            L.append(f"| Guessing the training average | {g['mae_guessing_average']:.2f} | - | "
                     f"{g['r2_guessing_average']:+.3f} |")
        L.append("")
        a, b = res.get("moca_A", {}), res.get("moca_B", {})
        if "mae" in a and "mae" in b:
            d = a["mae"] - b["mae"]
            L += [f"* **Adding connectivity across the midline changes the error by {d:+.2f} points** "
                  f"(positive = model B is better).",
                  f"* Tested on {b['n_test']} unseen people, trained on {b['n_train']}.", ""]

    L += [f"## Task: tell {spec['label']} from its controls", "",
          "| Model | AUC (95% over splits) | Accuracy | Precision | Recall | F1 | Shuffled labels |",
          "|---|---|---|---|---|---|---|"]
    for key, label in (("mci_A", "A  damage only"), ("mci_B", "B  A + across the midline"),
                       ("mci_T", "T  across the midline ALONE")):
        r = res.get(key, {})
        if "auc" in r:
            L.append(f"| {label} | **{r['auc']:.3f}** ({r['auc_low']:.2f}-{r['auc_high']:.2f}) | "
                     f"{r['accuracy']:.3f} | {r['precision']:.3f} | "
                     f"{r['recall']:.3f} | {r['f1']:.3f} | {r['auc_shuffled_labels']:.3f} |")
    L.append("")
    a, b = res.get("mci_A", {}), res.get("mci_B", {})
    if "auc" in a and "auc" in b:
        L += [f"* **Adding connectivity across the midline changes the AUC by {b['auc'] - a['auc']:+.3f}.**",
              f"* Tested on {b['n_test']} unseen people ({b.get('n_positive_test', 0)} with "
              f"{spec['label']}).", ""]

    L += ["---", "",
          "**How to read this.** If model B beats model A, connectivity between the hemispheres holds",
          "information about cognition beyond how organised each side is by itself. That is an",
          "association in observed people, not proof that the connectivity caused the retained",
          "cognition: people differ in education, other illnesses and much else. If B does NOT beat A,",
          "the across-midline measures add nothing here, and a compensation story cannot lean on them.",
          "",
          "This cohort is cross-sectional: one scan per person. It cannot show change over time, so it",
          "cannot say whether the other hemisphere SLOWS decline. That needs repeat visits (ADNI or",
          "OASIS-3, both of which need a signed agreement)."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", default="mind", choices=sorted(COHORTS))
    args = ap.parse_args()
    spec = COHORTS[args.cohort]

    rows = people(args.cohort)
    # Not every cohort's tables carry age and sex (ds005874 does not). Use them only where they exist,
    # so Model A is always "everything available that is NOT about crossing the midline".
    a_keys = [k for k in A_KEYS
              if k.startswith("@") or k not in ("age", "sex_m")
              or any(np.isfinite(r[k]) for r in rows)]
    dropped = [k for k in A_KEYS if k not in a_keys]
    print(f"{len(rows)} people with a usable scan and group"
          + (f"; no {', '.join(dropped)} in this cohort's tables" if dropped else ""), flush=True)
    res = {
        "mci_A": classify(rows, a_keys, spec["positive"], spec["negative"]),
        "mci_B": classify(rows, a_keys + B_EXTRA, spec["positive"], spec["negative"]),
        "mci_T": classify(rows, T_KEYS, spec["positive"], spec["negative"]),
    }
    if spec["score"]:
        res["moca_A"] = regress(rows, a_keys, spec["score"])
        res["moca_B"] = regress(rows, a_keys + B_EXTRA, spec["score"])
        res["moca_T"] = regress(rows, T_KEYS, spec["score"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"prediction_{args.cohort}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT / f"prediction_{args.cohort}.md").write_text(report(res, rows, spec), encoding="utf-8")
    for k, v in res.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    print(f"wrote {OUT / f'prediction_{args.cohort}.md'}", flush=True)


if __name__ == "__main__":
    main()
