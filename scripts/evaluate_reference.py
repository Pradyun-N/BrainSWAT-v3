"""How accurate is the comparison? Train on one half of the real people, test on the other half.

    python scripts/evaluate_reference.py            # needs scripts/build_reference.py first

Everything here is measured on people the models never saw (the TEST half, chosen by a hash of the
person's id in src/brain_model/reference.py), and every test has a control:

  1. PATIENT OR NOT (category B): stroke patients vs healthy controls, from the 180 twin correlations.
     Control: the same model with the labels shuffled, which should land at chance (AUC 0.5).
  2. THE PLAIN NUMBER THE PANEL SHOWS: how well "how many areas sit below the healthy band" alone
     separates test patients from test healthy people. This matters because it is what a doctor reads.
  3. HOW MUCH LANGUAGE IS KEPT (category B): predict WAB-AQ for unseen patients.
     Controls: lesion size alone, and always guessing the training average.
  4. CATEGORY A, from resting EEG: dementia vs healthy (AUC), and the memory score MMSE (R^2),
     with the same shuffled-label control.

Writes results/reference/accuracy.md and accuracy.json. An association is not proof of cause, and a
score here says how well the comparison sorts people - not that anything was healed.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from brain_model.reference import build_band, compare  # noqa: E402

OUT = ROOT / "results" / "reference"


def _people():
    """Rebuild the cohorts (fast: the heavy part is cached in external/)."""
    import build_reference as B
    groups = {"healthy": B.healthy_people(None),
              "stroke": B.load_fmri_people(B.EXT / "arc_fc", "stroke", "stroke", "B",
                                           scores=B.wab_scores(), score_name="WAB-AQ"),
              "alz": B.eeg_people(),
              "mind": B.mind_people(None) if (B.EXT / "mind_fc").exists() else [],
              "mnd": B.mnd_people(None) if (B.EXT / "mnd_fc").exists() else []}
    return groups


def _xy(people):
    return np.vstack([np.asarray(p.profile, float) for p in people])


def classify(train, test, labels_train, labels_test, seed=0):
    """Logistic regression, trained on TRAIN people, scored on TEST people. Returns AUC and a shuffled control."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fit(y):
        m = make_pipeline(SimpleImputer(), StandardScaler(),
                          LogisticRegression(max_iter=4000, C=0.1))
        m.fit(train, y)
        return m.predict_proba(test)[:, 1]

    auc = float(roc_auc_score(labels_test, fit(labels_train)))
    rng = np.random.default_rng(seed)
    shuffled = [float(roc_auc_score(labels_test, fit(rng.permutation(labels_train)))) for _ in range(5)]
    return {"auc": auc, "shuffled_control_auc": float(np.mean(shuffled)), "n_train": int(len(train)),
            "n_test": int(len(test)), "positives_in_test": int(np.sum(labels_test))}


def regress(train, test, y_train, y_test):
    """RidgeCV trained on TRAIN, scored on TEST. Also reports always-guessing-the-average."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20)))
    m.fit(train, y_train)
    pred = m.predict(test)
    flat = np.full_like(y_test, float(np.mean(y_train)))
    return {"r2": float(r2_score(y_test, pred)), "mae": float(mean_absolute_error(y_test, pred)),
            "r2_guessing_the_average": float(r2_score(y_test, flat)),
            "mae_guessing_the_average": float(mean_absolute_error(y_test, flat)),
            "correlation": float(np.corrcoef(y_test, pred)[0, 1]) if len(y_test) > 2 else float("nan"),
            "n_train": int(len(train)), "n_test": int(len(test))}


def auc_of(values, labels):
    from sklearn.metrics import roc_auc_score
    v, l = np.asarray(values, float), np.asarray(labels)
    ok = np.isfinite(v)
    return float(roc_auc_score(l[ok], v[ok])) if len(set(l[ok])) == 2 else float("nan")


def main() -> int:
    groups = _people()
    res: dict = {}

    healthy, stroke = groups["healthy"], groups["stroke"]
    if healthy and stroke:
        tr = [p for p in healthy + stroke if p.split == "train"]
        te = [p for p in healthy + stroke if p.split == "test"]
        y_tr = np.array([p.group == "stroke" for p in tr], int)
        y_te = np.array([p.group == "stroke" for p in te], int)
        res["stroke_vs_healthy"] = classify(_xy(tr), _xy(te), y_tr, y_te)

        # 2. the plain number the panel shows, from the TRAIN healthy band only
        hband = build_band([p for p in healthy if p.split == "train"], "train")
        ext = [compare(p.profile, hband, hband)["extent_percent"] for p in te]
        corr = [compare(p.profile, hband, hband)["correlation_with_healthy"] for p in te]
        res["panel_numbers"] = {
            "areas_below_healthy_band_auc": auc_of(ext, y_te),
            "correlation_with_healthy_auc": auc_of(-np.array(corr), y_te),
            "median_extent_percent_patients": float(np.nanmedian(np.array(ext)[y_te == 1])),
            "median_extent_percent_healthy": float(np.nanmedian(np.array(ext)[y_te == 0])),
            "n_test": int(len(te))}

    scored = [p for p in stroke if p.score is not None]
    if len(scored) > 20:
        # A test with NO cohort confound: everyone here is an ARC stroke patient, same study, same
        # scanners. Can the twin pattern tell the more affected half from the less affected half?
        med = float(np.median([p.score for p in scored]))
        tr = [p for p in scored if p.split == "train"]
        te = [p for p in scored if p.split == "test"]
        res["severe_vs_mild_within_stroke"] = classify(
            _xy(tr), _xy(te),
            np.array([p.score < med for p in tr], int), np.array([p.score < med for p in te], int))
        res["severe_vs_mild_within_stroke"]["cut_point_wab_aq"] = med
    if len(scored) > 20:
        tr = [p for p in scored if p.split == "train"]
        te = [p for p in scored if p.split == "test"]
        y_tr = np.array([p.score for p in tr], float)
        y_te = np.array([p.score for p in te], float)
        res["kept_language"] = regress(_xy(tr), _xy(te), y_tr, y_te)
        les_tr = np.array([[p.extras.get("lesion_ml", np.nan)] for p in tr], float)
        les_te = np.array([[p.extras.get("lesion_ml", np.nan)] for p in te], float)
        if np.isfinite(les_tr).any():
            res["kept_language_lesion_size_only"] = regress(les_tr, les_te, y_tr, y_te)
            res["kept_language_both"] = regress(np.hstack([_xy(tr), les_tr]),
                                                np.hstack([_xy(te), les_te]), y_tr, y_te)

    # EARLY DETECTION (what the owner asked for): people with mild cognitive impairment against
    # cognitively normal people of the SAME age, scanned in the SAME study. No cohort confound, and
    # no diagnosis of dementia yet - this is the question a doctor actually faces early on.
    mind = groups.get("mind") or []
    cn = [p for p in mind if p.group == "cognitively_normal"]
    mci = [p for p in mind if p.group == "mild_cognitive_impairment"]
    if len(cn) > 10 and len(mci) > 8:
        both = cn + mci
        tr = [p for p in both if p.split == "train"]
        te = [p for p in both if p.split == "test"]
        y_tr = np.array([p.group == "mild_cognitive_impairment" for p in tr], int)
        y_te = np.array([p.group == "mild_cognitive_impairment" for p in te], int)
        if len(set(y_te)) == 2 and len(set(y_tr)) == 2:
            res["early_memory_trouble_vs_same_age_healthy"] = classify(_xy(tr), _xy(te), y_tr, y_te)
            res["early_memory_trouble_vs_same_age_healthy"]["people"] = {
                "cognitively_normal": len(cn), "mild_cognitive_impairment": len(mci)}
        scored = [p for p in both if p.score is not None]
        s_tr = [p for p in scored if p.split == "train"]
        s_te = [p for p in scored if p.split == "test"]
        if len(s_te) > 8 and len(s_tr) > 20:
            res["moca_from_the_pattern"] = regress(_xy(s_tr), _xy(s_te),
                                                   np.array([p.score for p in s_tr], float),
                                                   np.array([p.score for p in s_te], float))

    # Motor neurone disease: the cleanest test we have, because the cohort brought its own controls,
    # scanned in the same study on the same scanner.
    mnd = groups.get("mnd") or []
    if len(mnd) > 12 and len({p.group for p in mnd}) == 2:
        tr = [p for p in mnd if p.split == "train"]
        te = [p for p in mnd if p.split == "test"]
        y_tr = np.array([p.group == "mnd" for p in tr], int)
        y_te = np.array([p.group == "mnd" for p in te], int)
        if len(set(y_te)) == 2 and len(set(y_tr)) == 2:
            res["motor_neurone_vs_its_own_controls"] = classify(_xy(tr), _xy(te), y_tr, y_te)

    alz = groups["alz"]
    if alz:
        tr = [p for p in alz if p.split == "train"]
        te = [p for p in alz if p.split == "test"]
        y_tr = np.array([p.group in ("alzheimers", "frontotemporal") for p in tr], int)
        y_te = np.array([p.group in ("alzheimers", "frontotemporal") for p in te], int)
        if len(set(y_te)) == 2:
            res["dementia_vs_healthy_eeg"] = classify(_xy(tr), _xy(te), y_tr, y_te)
        a_tr = [p for p in tr if p.group == "alzheimers"]
        a_te = [p for p in te if p.group == "alzheimers"]
        if len(set(y_te)) == 2 and len(a_te) > 3:
            res["alzheimers_vs_healthy_eeg"] = classify(
                _xy([p for p in tr if p.group in ("alzheimers", "healthy")]),
                _xy([p for p in te if p.group in ("alzheimers", "healthy")]),
                np.array([p.group == "alzheimers" for p in tr if p.group in ("alzheimers", "healthy")], int),
                np.array([p.group == "alzheimers" for p in te if p.group in ("alzheimers", "healthy")], int))
        ms_tr = [p for p in tr if p.score is not None]
        ms_te = [p for p in te if p.score is not None]
        if len(ms_te) > 5:
            res["mmse_from_eeg"] = regress(_xy(ms_tr), _xy(ms_te),
                                           np.array([p.score for p in ms_tr], float),
                                           np.array([p.score for p in ms_te], float))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "accuracy.json").write_text(json.dumps(res, indent=1))

    L = ["# How accurate is the comparison with real people?", "",
         "Every number below is measured on people the model never saw: the people are split into a",
         "training half and a testing half by a hash of their id, the model learns on the training half",
         "only, and is scored on the testing half.", ""]
    if "stroke_vs_healthy" in res:
        r = res["stroke_vs_healthy"]
        L += ["## 1. Is this a patient or a healthy brain? (category B, resting fMRI)", "",
              f"* **AUC {r['auc']:.3f}** on {r['n_test']} unseen people "
              f"({r['positives_in_test']} stroke), trained on {r['n_train']}.",
              f"* Shuffled-label control: AUC {r['shuffled_control_auc']:.3f} (chance is 0.5).", "",
              "**Read this number carefully.** The patients and the healthy people come from two",
              "different studies (ARC and ABIDE): different scanners, different scan lengths and",
              "different ages. Some of this score is telling the two STUDIES apart, not the two brains,",
              "so it is an upper bound and not evidence on its own. The test below has no such problem:",
              "there, every person is an ARC stroke patient scanned in the same study.", ""]
    if "severe_vs_mild_within_stroke" in res:
        r = res["severe_vs_mild_within_stroke"]
        L += ["## 1b. More affected or less affected? (stroke patients only, no cohort confound)", "",
              f"* **AUC {r['auc']:.3f}** on {r['n_test']} unseen patients, split at WAB-AQ "
              f"{r['cut_point_wab_aq']:.1f}; shuffled control {r['shuffled_control_auc']:.3f}.", ""]
    if "panel_numbers" in res:
        r = res["panel_numbers"]
        L += ["## 2. The plain numbers the panel shows", "",
              f"* \"Areas below the healthy band\": AUC {r['areas_below_healthy_band_auc']:.3f}. "
              f"Median {r['median_extent_percent_patients']:.0f}% of areas for patients vs "
              f"{r['median_extent_percent_healthy']:.0f}% for healthy people.",
              f"* \"How closely the pattern follows a healthy brain\": AUC "
              f"{r['correlation_with_healthy_auc']:.3f}.", ""]
    if "kept_language" in res:
        r = res["kept_language"]
        L += ["## 3. How much language is kept (WAB-AQ, 0-100), for unseen patients", "",
              "| Information used | R² | Average error (points) |", "|---|---|---|",
              f"| Left-right twin correlation (180 areas) | {r['r2']:.3f} | {r['mae']:.1f} |"]
        if "kept_language_lesion_size_only" in res:
            a, b = res["kept_language_lesion_size_only"], res["kept_language_both"]
            L += [f"| Lesion size only | {a['r2']:.3f} | {a['mae']:.1f} |",
                  f"| Both together | {b['r2']:.3f} | {b['mae']:.1f} |"]
        L += [f"| Always guessing the training average | {r['r2_guessing_the_average']:.3f} | "
              f"{r['mae_guessing_the_average']:.1f} |",
              "", f"Tested on {r['n_test']} unseen patients, trained on {r['n_train']}.", ""]
    if "early_memory_trouble_vs_same_age_healthy" in res:
        r = res["early_memory_trouble_vs_same_age_healthy"]
        L += ["## 3b. EARLY DETECTION: mild cognitive impairment vs healthy people of the same age", "",
              f"* **AUC {r['auc']:.3f}** on {r['n_test']} unseen people "
              f"({r['positives_in_test']} with early memory trouble), trained on {r['n_train']}.",
              f"* Shuffled-label control: AUC {r['shuffled_control_auc']:.3f}.",
              f"* The cohort holds {r['people']['cognitively_normal']} cognitively normal older adults and "
              f"{r['people']['mild_cognitive_impairment']} with mild cognitive impairment, all scanned in",
              "  the same study, so age and scanner cannot explain a difference. Nobody here has a",
              "  dementia diagnosis: this is the early question, before the disease is named.", ""]
    if "moca_from_the_pattern" in res:
        r = res["moca_from_the_pattern"]
        L += ["## 3c. The thinking score (MoCA, 0-30) from the left-right pattern, for unseen people", "",
              f"* R² {r['r2']:.3f}, average error {r['mae']:.1f} points (guessing the average: "
              f"R² {r['r2_guessing_the_average']:.3f}, {r['mae_guessing_the_average']:.1f}), "
              f"on {r['n_test']} people.", ""]
    if "motor_neurone_vs_its_own_controls" in res:
        r = res["motor_neurone_vs_its_own_controls"]
        L += ["## 4. Motor neurone disease vs the same study's own controls (category A)", "",
              f"* **AUC {r['auc']:.3f}** on {r['n_test']} unseen scans "
              f"({r['positives_in_test']} with the disease), trained on {r['n_train']}.",
              f"* Shuffled-label control: AUC {r['shuffled_control_auc']:.3f}.",
              "* This cohort brought its own controls, scanned in the same study on the same scanner,",
              "  so nothing here is telling two studies apart. It is the cleanest test in this report.", ""]
    for key, title in (("dementia_vs_healthy_eeg", "Dementia (Alzheimer's or frontotemporal) vs healthy"),
                       ("alzheimers_vs_healthy_eeg", "Alzheimer's vs healthy")):
        if key in res:
            r = res[key]
            L += [f"## Category A, resting EEG: {title}", "",
                  f"* **AUC {r['auc']:.3f}** on {r['n_test']} unseen people; shuffled control "
                  f"{r['shuffled_control_auc']:.3f}.", ""]
    if "mmse_from_eeg" in res:
        r = res["mmse_from_eeg"]
        L += ["## Category A: the memory score (MMSE) from EEG, for unseen people", "",
              f"* R² {r['r2']:.3f}, average error {r['mae']:.1f} points "
              f"(guessing the average: R² {r['r2_guessing_the_average']:.3f}, "
              f"{r['mae_guessing_the_average']:.1f} points), on {r['n_test']} people.", ""]
    L += ["---", "", "These scores say how well the comparison sorts people. They are not a claim that",
          "anything was healed: the model only reports how much function is kept.", ""]
    (OUT / "accuracy.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
