# Brain SWAT v3 — requirements

**Status: the live requirements.** Started 2026-12-30 as a copy of `TwoHemisphereBrainModel2`
(branch `brain-swat-v3`, repo <https://github.com/Pradyun-N/BrainSWAT-v3>). The old project is untouched.

Older documents are history: `docs/requirements.md` (the original form) and
`docs/project_requirements.md` (the broad all-diseases plan). Where they disagree with this file, this wins.

**(open)** marks a decision still needed from the owner.

---

## 1. Disease categories are the backbone

`R3-GRP-1` The project is organised by **category**, not by individual disease. A patient belongs to
**one** category. The category decides what is measured, what is predicted, and what can be offered.

`R3-GRP-2` **Category A — detect, then strengthen.** The neurons themselves degenerate, slowly and
detectably. No new neurons are made: the work is to find it early and keep the surviving ones firing.
Leads with **early Alzheimer's**; late-stage tissue loss is out of scope.

`R3-GRP-3` **Category B — restore the connection.** Sudden damage from outside, with no early warning.
The cell bodies are alive; the route out to the limb is cut. The work is to reopen that route.
Leads with **one-limb weakness after stroke**.

`R3-GRP-4` Each category gets its own question, hypothesis, method and result. They are never merged
into one claim. Other diseases stay in the code and are named as future work.

`R3-GRP-5` **(open)** Category B needs a mechanism the model lacks: a healthy cell body with a cut
output, and repair of that route driven by repeated activity. This must be squared with "retained
function, not healing": the proposal is that **repairing a cut connection is in scope, regrowing dead
tissue is not**.

---

## 2. One screen, one category

`R3-UI-1` The two-hemisphere model is the centre of the tool and never leaves the screen.

`R3-UI-2` **A and B are chosen from the same screen, not a separate start page.** The category switch
sits in the workspace itself, so a doctor enters once and stays there.

`R3-UI-3` Inside a category, the four steps are **tabs along the bottom**: Identify, Evaluate, Predict
and simulate, Recommend. Tabs never cross categories.

`R3-UI-4` Each category shows its own measures. Different panels per category are correct.

`R3-UI-5` New functionality is added inside a category, so it is clear which one it serves.

### Carried over from the existing viewer — none of this may be lost
`R3-VIEW-1` Black background; left and right hemispheres as two 3D models, each rotatable on its own.
`R3-VIEW-2` **Separate view and Together view**, with the strongest real callosal fibres drawn and
pulses showing which way signals travel.
`R3-VIEW-3` Connected / Split-brain toggle; colouring by damage, by input from the other side, or by
activity; area outlines; network view; function colours.
`R3-VIEW-4` Click any of the 360 areas to start a disorder there.
`R3-VIEW-5` **Time play**: the time slider and playback of a run, step by step.
`R3-VIEW-6` **AI plan**: the predicted plan shown against standard care and the split-brain control,
with help arcs, stimulation flashes and repetition counters.
`R3-VIEW-7` **Time trajectory**: the weekly curve of function over the run.
`R3-VIEW-8` 827 measured left-right fibres with their strengths, 360 Glasser areas, 32,492 surface
points a side, from `data/processed/hcp_brain.npz`.

---

## 3. Built for a clinician

`R3-DOC-1` A doctor must be able to navigate it unaided and reach a result.

`R3-DOC-2` It follows what a doctor already does, and shows where the tool adds something:
**Identify** (support the diagnosis) → **Evaluate** (how far, how fast) → **Predict** (what happens
next) → **Recommend** (what to do, and what it buys).

`R3-DOC-3` Inputs a doctor can supply:
- **Category A:** structural MRI, resting fMRI, EEG, earlier visits; MMSE, MoCA, delayed recall,
  medial temporal atrophy, blood p-tau217, amyloid status, APOE4.
- **Category B:** CT or MRI, lesion outline, X-ray, EMG or nerve conduction, EEG; affected limb, days
  since the event, Fugl-Meyer, ARAT, grip, and whether a signal still reaches the muscle.

`R3-DOC-4` The current patient is **laid over the reference group** and over their own earlier visits,
on the hemispheres and in the numbers.

`R3-DOC-5` Every screen states what the tool is not: a decision aid, not a diagnosis or a treatment.

---

## 4. The simulation

`R3-SIM-1` Sliders the doctor can drag: stimulation strength, sessions a week, sleep, repetitions,
start day, and how much help comes from the healthy side. Targets and mechanism are chosen from a list.

`R3-SIM-2` **The tool suggests the answer before the doctor touches anything.** A search over the
model returns the recommended strength, dose, target areas and mechanism, marked as the suggested
setting, which the doctor can then move away from.

`R3-SIM-3` The headline output is **time bought**:
- Category A: how much longer before the next area is lost — how far the progression is slowed.
- Category B: how much function returns and how many weeks sooner.

`R3-SIM-4` It must answer, per patient: **which areas to stimulate, how much, by what mechanism, and
what that is predicted to buy.** Always against standard care, no treatment, and the split brain.

`R3-SIM-5` Every number is labelled by where it came from: MEASURED (our own runs), PUBLISHED (human
studies), or MODEL (the simulation). Stand-in arithmetic is labelled as such until the model is fitted.

---

## 5. Data

`R3-DATA-1` **In hand now:**
- 473 healthy people (ABIDE) — the normal left-right range
- 163 stroke patients (ARC ds004884) — language kept
- 88 EEG recordings (ds004504) — dementia vs healthy
- **402 resting scans from 96 ARC patients with repeat visits** — found 2026-12-30, being processed
  by `scripts/arc_timeline.py` into `external/arc_sessions/`. This is the first real timeline data.

`R3-DATA-2` **Needs a signature from the owner, so it cannot be downloaded automatically:**
OASIS-3 (1,379 people, repeat MRI and PET, resting fMRI) and ADNI (resting fMRI, MCI to Alzheimer's
conversion). Both are the only realistic source of a category-A reference group.

`R3-DATA-3` ATLAS v2.0 gives 655 public stroke scans with traced lesions but **no movement scores**.
ENIGMA Stroke Recovery pools 2,100+ patients with Fugl-Meyer, but the data stay at each site and are
not downloadable.

`R3-DATA-4` Derived per-person data stays in `external/` and is never committed.

---

## 6. Rules kept from before

`R3-KEEP-1` No claim to heal or cure; the output is function **kept**, and what the other hemisphere
supports. See `R3-GRP-5` for the one proposed exception.
`R3-KEEP-2` Every number has a real citation. Assumptions are labelled and swept.
`R3-KEEP-3` There is always a control, the split brain first among them.
`R3-KEEP-4` Repair must rest on **published human research**, not on the simulation. Where the human
evidence is thin, as it is for activity-driven nerve repair, the claim is kept modest.
`R3-KEEP-5` Tests are updated and run with every change.

---

## 8. How the suggestion is produced (built 2026-12-30)

`scripts/suggest.py` answers `R3-SIM-2` (the tool suggests the setting, the doctor may then change it).
It is a **search over the two-hemisphere model, not a trained predictor**: every setting it offers is
really simulated and compared with the controls, in three passes.

1. **Where** on the healthy side: each pre-screened healthy area is tried excited (+0.5) and calmed
   (-0.3) with the patient's own practice, against practice alone.
2. **How much**: the winning site at stimulation 0.25 / 0.5 / 1.0, crossed with the practice kinds
   (A: practice, sleep replay, imagery; B: those plus BCI and VNS).
3. **When**: the whole plan started on different days (B: the golden period, days 3-90; A: day 1, 30, 90).

The suggestion is then run against **standard care, today's standard target, no plan and the split
brain**, keeping the full runs, so `what_it_buys` can report points of function kept, weeks saved
(B), and months later per Braak stage (A). Output: `results/suggest/<name>/suggestion.json`, every
number carrying `label: "MODEL"`. Ranking differs by category: B ranks by reaching the goal soonest
(the project's existing `rank_key`), A by the most function kept, then by the worst week.

`R3-SIM-7` **The success measure for both categories is function KEPT, how much of it the other side
supports, and how much the job climbs back from its worst week** (owner's decision, 2026-12-30).
"Weeks to the goal" is not used: with tissue repair off the job never returns to the goal, so every
plan ties at "never reached" and the measure decides nothing. The climb back is reported but NOT
ranked on -- a plan that crashes and recovers to the same place as one that never fell is not better.
Fugl-Meyer stays on the category-B screen as a clearly marked gap (`R3-TODO-2`).

`R3-SIM-8` **The controls must be scored on the same hours as the plan.** Function is scored only on
hours with no practice and no recent practice, so a plan with practice loses hours from its score
that a plan without practice keeps. Measured on the stroke patient: practice came out 2.09 points
BELOW no therapy at all, against a seed-to-seed spread of 0.05 points -- and the gap was still there
with the practice input turned down to **zero** (52.26% vs 54.54%), while raising the input to 2.0
slightly raised function (52.69%). So it is the scoring mask, not the practice. Every comparison now
runs against `no_plan_same_hours`: the same practice hours with no input at all.
`scripts/check_practice.py` is the check; rerun it after any change to scoring.

`R3-SIM-6` **A first, deliberately small search on category A (6 healthy areas, 180 days, severity
0.60) found almost nothing to recommend**: the best plan kept only +0.2 points of function more than
no plan at all and moved no Braak stage, while cutting the corpus callosum cost 12.5 points. The full
search (12 areas, 540 days) is running; this line is updated when it finishes. Read plainly: in this model the healthy
side is **already** carrying a large share of the memory job, and extra stimulation adds almost
nothing on top. Until a fuller search or better settings change that, the category-A screens must not
promise months of delay. This is a result to report, not a bug to hide.

---

## 9. The application (built 2026-12-30)

`scripts/swat3.py` is the v3 tool, a **separate application** from `scripts/explore.py`: the owner
asked on 2026-12-30 for a new one rather than changes to the existing viewer, so that viewer is
untouched and keeps its own port.

    python scripts/swat3.py            # http://127.0.0.1:8790/

**It is the Brain SWAT viewer with the v3 layer on top** (owner's decision, 2026-12-30: a first
version with its own cut-down renderer lost the look and feel of the viewer and was replaced).
`swat3_template.html` is a copy of `viewer_template.html` plus the v3 layer, and the app is served by
the same `CareService`, so nothing of the viewer is lost: the two hemispheres as their own 3D models
on black, area outlines and names, the network view, the real bridge fibres and their strength, the
time play with speed, colour-by, the spread risk, the therapy race, the healthy-side treatments, the
AI plan and the function chart (`R3-VIEW-1..8`, `R3-KEEP-*`).

The v3 layer adds, and only adds:
  * the category in the header, with the disease tab bar filtered to that category (`R3-UI-1`, one screen);
  * the four steps as tabs along the bottom, which put their own section on top of the Clinic panel (`R3-UI-2`);
  * "Suggest a plan", which runs the real search and can be put straight into the viewer's own plan controls.

A step section that fails is caught and shown as a message, so a fault in the v3 layer can never take
the brains down with it. A test asserts that the old `viewer_template.html` never gains the v3
chrome, so the existing app on its own port stays exactly as it is.

Endpoints: the viewer's own (`/api/simulate`, `/api/predict`, `/api/risk`, `/api/options`,
`/api/healthy`, `/api/intake`, `/api/diseases`, `/api/disease/save`) plus `/api/suggest` +
`/api/suggest/status` (the real search of `src/brain_model/suggest.py`, minutes, polled so the page
stays usable).

`R3-APP-1` Every disease is in category A, in category B, or named in `uncategorised()`. Epilepsy and
the generic "spreading" profile are in neither yet, and a test enforces that none can quietly vanish.
`R3-APP-2` The search behind "Suggest a plan" is the same code as `python scripts/suggest.py`, so the
app and the command line can never disagree.
`R3-APP-3` When the search finds almost nothing (as it does for category A today), the app says so on
the screen instead of showing a flattering number.

## 10. Real people to compare a patient with (built 2026-12-30)

The owner asked for reference data from the web for both categories, so that when a new patient's data
arrives it can be laid over real people and the extent of the damage read off; and for a training set
and a testing set, so we can say how accurately the prediction works.

**Cohorts on disk** (all open, no access request; they live in `external/`, are never edited and never
committed): ABIDE controls, 475 healthy brains with 360-area resting signals; the Aphasia Recovery
Cohort, 161 stroke patients with a real language score (WAB-AQ); OpenNeuro ds004504, 88 people's
resting EEG with a memory score (36 Alzheimer's, 23 frontotemporal, 29 healthy); OpenNeuro ds005874
(36 motor neurone disease, 23 controls) still downloading.

`R3-REF-1` A patient is never compared with a band they helped build. People are split into a training
half and a testing half by a hash of their own id (`src/brain_model/reference.py`, 30% held back), so
the split is the same on every machine and in every run, and the bands use the training half only.
`R3-REF-2` The comparison a doctor reads is four plain numbers: how closely this brain's left-right
pattern follows a healthy brain, how closely it follows a real patient's, how many of the 180 area
pairs sit below the healthy band (the extent), and where the patient falls among healthy people (0-100).
`R3-REF-3` Every accuracy number is measured on the testing half and printed next to a control
(a shuffled-label model, lesion size alone, or always guessing the average):
`results/reference/accuracy.md`, from `python scripts/evaluate_reference.py`.
`R3-REF-4` Where two cohorts come from different studies, the report says so on the same line as the
score, because part of such a score is telling the studies apart rather than the brains.
`R3-REF-5` Areas a scan could not measure stay missing. They are never filled in.

**What the first run found** (held-out people only):

| Question | Result | Control |
|---|---|---|
| Stroke patient or healthy brain? (fMRI) | AUC 0.999 | shuffled labels 0.548 — but the two cohorts are different studies, so this is an upper bound |
| More affected or less affected, within ARC only? | AUC 0.716 | shuffled labels 0.470 |
| "Area pairs below the healthy band", the number on screen | AUC 0.949; 39% of areas for patients vs 8% for healthy | — |
| How much language is kept (WAB-AQ) | R² 0.153 from the twin pattern; lesion size alone 0.422 | guessing the average −0.093 |
| Dementia or healthy, from resting EEG (category A) | AUC 0.893 | shuffled labels 0.503 |
| Alzheimer's or healthy, from resting EEG | AUC 0.836 | shuffled labels 0.411 |
| Memory score (MMSE) from EEG | R² 0.292, ±3.9 points | guessing the average −0.148, ±5.2 points |

Honest reading: the left-right pattern tells patients from healthy people and sorts the more affected
from the less affected, but for *how much language is kept* the size of the lesion is still the better
single predictor, and adding the pattern to it did not help on this split. That is written down rather
than hidden.

`R3-REF-7` Category B now has a REAL movement outcome, not only language (this answers `R3-TODO-2`).
`python scripts/movement_scores.py` reads the open cohorts' own score tables (no extra library: a
`.xlsx` file is a zip of XML) and writes `results/reference/movement.md`: 14 chronic stroke patients
went from Fugl-Meyer 15.9 to 20.3 (**+4.4 points**, 7 of 14 gaining the 5 points a patient can feel),
and 13 more went from 30.4 to 33.5 (**+3.2 points**). Our stroke suggestion claims +4.3 points of kept
function over standard care, which sits inside that real range rather than above it — the comparison a
judge or a clinician will ask for.

`R3-REF-8` The motor neurone disease cohort (ds005874) is on disk: 118 resting scans over two sessions
each, 59 anatomical scans, 36 people with the disease and 23 controls. Its tables carry only
Case/Control and a prandial state, **no ALSFRS-R severity score**, so this cohort can give category A's
motor-neurone arm a patient-vs-control band but not a severity scale. A severity axis would need
another cohort.

`R3-REF-6` The app shows this under step 2 (Evaluate), "Compared with real people", from
`/api/reference`; one patient at a time can be laid over the band with
`python scripts/overlay_patient.py <scan>`. For the first ARC patient: r = 0.54 against 0.65 for
healthy people, 37% of measured area pairs below the healthy band, 9th percentile among healthy people.

---

## 6b. What the held-out tests showed (2026-12-31)

All numbers are on people the model never saw, each beside a control.
Full report: `results/reference/accuracy.md` (git-ignored, rebuild with
`scripts/build_reference.py` then `scripts/evaluate_reference.py`).

`R3-REF-9` **How alike are the left-right twins?** Measured on 475 healthy controls: mean twin
r = 0.633 (median 0.63, 10th-90th percentile 0.48-0.77), all 180 pairs measured. The similarity is
NOT uniform, and the gradient is the project's central finding:

| Most alike | r | Least alike | r |
|---|---|---|---|
| V1 (primary vision) | 0.91 | PI (insula) | 0.26 |
| V2 | 0.90 | IFJa (frontal) | 0.38 |
| V3 | 0.88 | IFJp (frontal) | 0.40 |
| POS1 | 0.88 | OFC (orbitofrontal) | 0.41 |
| Area 4 (primary motor) | 0.88 | LIPd | 0.42 |

Primary sensory and motor areas are near-identical twins; frontal and association areas are not.
This PREDICTS where the other hemisphere can and cannot help.

`R3-REF-10` **The gradient's prediction held on three diseases.**

| Disease | Where it lands | Twin r there | Held-out result | Chance control |
|---|---|---|---|---|
| Motor neurone (ds005874, own controls) | primary motor | 0.88 | **AUC 0.771** | 0.483 |
| Stroke severity (within ARC, no confound) | motor / language | high | **AUC 0.716** | 0.470 |
| Early Alzheimer's (MCI vs same-age healthy) | frontal association | 0.26-0.41 | AUC 0.592 (null) | 0.486 |

`R3-REF-11` **NEGATIVE RESULT, to be reported and not buried.** The left-right twin correlation in
resting fMRI does NOT detect Alzheimer's-type disease early. On 50 MCI and 62 cognitively normal
older adults from ds007857, scanned in the same study (so age and scanner cannot explain it):
AUC 0.592 against a shuffled-label control of 0.486. Predicting MoCA from the twin pattern gives
R2 -0.185, worse than guessing the average (-0.198). Category A's DETECTION claim therefore rests on
EEG (dementia AUC 0.893, Alzheimer's 0.836, MMSE R2 0.292), not on fMRI twin correlation.
This null is consistent with `R3-REF-9`: early Alzheimer's lands where the twins are least alike.

`R3-REF-12` **The simulation does not beat the raw wiring map.** The graphics-card fit (768,000
settings, AMD RX 6900 XT, `results/gpu_fit/summary.md`) chose "fibres only, left/right settings",
scoring 0.390 on held-out scanning sites. The plain fibre map with no simulation scores 0.401.
The shuffled-wiring control collapses to 0.120, and `mirror` is pinned at 0.000 in every repeat, so
the real wiring matters and the hemispheres are genuinely not mirror copies. But adding the twin
link reproduces the real twin correlation (0.63-0.75 against the measured 0.66) while LOWERING the
overall fit to 0.352: the model cannot currently match both at once. Both facts go in the write-up.

---

## 6c. Compensation: what can and cannot be proved (2027-01-01)

The owner asked for an AI model predicting how much the other hemisphere can help, and for proof
that the healthy side can slow early Alzheimer's. The honest scope, and what was measured:

`R3-COMP-1` **The proof asked for is not obtainable from any existing dataset.** No cohort observes
the same patient both with and without compensation. "No compensation" and "enhanced compensation"
are COUNTERFACTUALS: a calibrated model can estimate them, nothing can observe them. Everything
below that is labelled a simulation is a model result, not a patient outcome. The word "proved" is
not used anywhere in this project.

`R3-COMP-2` **RESAMPLING CHANGED TWO OF OUR HEADLINE NUMBERS** (`results/reference/robustness.md`,
`scripts/robustness.py`). Each accuracy in `accuracy.md` came from ONE train/test split. Re-run over
60 person-level splits:

| Test | People | Mean AUC | 95% range | Survives? |
|---|---|---|---|---|
| Stroke vs healthy (two studies) | 636 | 0.996 | 0.99-1.00 | yes, but confounded |
| **Severity within stroke (no confound)** | 161 | **0.746** | 0.64-0.85 | **YES** |
| **Alzheimer's vs healthy, EEG** | 65 | **0.879** | 0.77-0.99 | **YES** |
| **Dementia vs healthy, EEG** | 88 | **0.853** | 0.73-0.97 | **YES** |
| Early memory trouble vs same-age healthy | 112 | 0.634 | 0.50-0.80 | borderline |
| Motor neurone vs its own controls | 55 | 0.539 | 0.32-0.80 | **NO** |

The motor-neurone AUC of 0.771 in `accuracy.md` was ONE lucky split of 14 scans; over 60 splits the
average is 0.539 and the range includes chance. **It must not be quoted as a finding.** The right
statement is "55 people is too few to tell". Conversely the early-detection null softened slightly:
0.592 on one split, 0.634 over 60, with the range starting at chance - weak, not certainly absent.
The project's defensible claims are stroke severity and EEG-based dementia detection.

`R3-COMP-3` **The across-the-midline prediction, on real scans only** (`prediction_mind.md`,
`scripts/compensation_prediction.py`). The mentor's empirical question: does connectivity ACROSS the
hemispheres predict cognition better than within-hemisphere damage alone? Model A holds no feature
that crosses the midline; Model B adds the 180 twin values; Model T uses the across-midline
information alone. On 114 people (50 MCI, 62 same-age normal) with MoCA scores, over 60
person-level splits, no model beat guessing the average for MoCA, and none separated MCI from normal
reliably. **Across-midline connectivity adds nothing here beyond damage alone.** Consistent with
`R3-REF-9`: early Alzheimer's lands where the twins are least alike.

`R3-COMP-4` The cohort is cross-sectional, one scan per person, so it CANNOT answer whether the
other hemisphere slows decline, or buy-time questions. That needs repeat visits (ADNI or OASIS-3,
both requiring a signed agreement: `R3-TODO-1`). This is now the main blocker on the owner's
question, not compute.

`R3-COMP-5` **The three-condition simulation, stroke-type damage** (`results/compensation/report.md`,
2700 cases: 180 areas x 3 severities x 5 seeds, same damage, job, length and random noise in each
condition; only what the other hemisphere may do changes).

| Condition | Retained function | 95% interval |
|---|---|---|
| A no compensation (callosum cut) | 0.743 | 0.737-0.749 |
| B natural compensation | 0.792 | 0.787-0.797 |
| C enhanced compensation | 0.805 | 0.800-0.810 |

support (B-A) +0.049 (+0.046 to +0.051); enhanced gain (C-B) +0.013 (+0.012 to +0.015).
B above A is partly true BY CONSTRUCTION (the bridge adds input), so it is not the evidence.

`R3-COMP-6` **THE GRADIENT TEST is the evidence, and it passed.** Does the support the model
produces track the twin correlation MEASURED in 475 real people? The model was never fitted to make
this happen, so it could have failed. Over 2700 cases: **r = +0.192**, against a shuffled-area
control where 95% of shuffles stay within +/-0.038. Per area: L_V1 (twin 0.91) support +0.184,
L_V2 (0.90) +0.189, L_V3 (0.88) +0.185, against L_IFJp (0.40) +0.025, L_IFJa (0.38) +0.016,
L_PI (0.26) +0.016 - an eleven-fold difference between the most and least alike twins. The help the
model gives is largest exactly where the two hemispheres are genuinely most alike in real people.
(An earlier partial run showed r = -0.166: the cases ran in alphabetical area order, so the sample
was biased. `scripts/compensation_experiment.py` now shuffles the case order.)

`R3-COMP-7` **Alzheimer's-type damage, the owner's question** (`results/compensation/alzheimers/`,
300 cases from the `configs/diseases/alzheimers.yaml` profile: tau seeded in the entorhinal areas of
BOTH sides, left 1.0 and right 0.8, memory job, 180 days).

| Condition | Helper side also ill (the real disease) | Helper side kept healthy (a what-if) |
|---|---|---|
| A no compensation | 0.305 | 0.305 |
| B natural | 0.465 | 0.523 |
| C enhanced | 0.593 | 0.605 |
| support (B-A) | **+0.160** | **+0.218** |

* **27% of the available support is lost because the hemisphere meant to help is itself becoming
  ill.** This is the central difficulty of category A and it does not arise in category B: after a
  stroke the other side is healthy, in Alzheimer's it is not.
* **Support falls as the disease advances**: +0.174 at severity 0.30, +0.166 at 0.45, +0.159 at 0.60,
  +0.153 at 0.75, +0.148 at 0.90. In the model, earlier means more function held - which is an
  argument FOR early detection, from the simulation side.
* Enhanced compensation adds far more in Alzheimer's (+0.127) than after a stroke (+0.013), because
  much more of the network is still alive to recruit.

`R3-COMP-8` **What none of this shows.** These are model results from a calibrated simulation, not
patient outcomes. They do not show that stimulating a person would keep this much function, and
nothing here says the disease was slowed, healed or cured. The empirical arm (`R3-COMP-3`) found no
support for the idea in real MCI scans, and the detection arm (`R3-COMP-2`) found the twin pattern
cannot spot early Alzheimer's reliably. **The simulation and the real data disagree**, and that
disagreement is the honest headline: the mechanism behaves as the biology predicts inside the model,
and is not yet visible in real early-Alzheimer's data.

`R3-COMP-9` **"By what time?" - how much time the help buys** (Alzheimer's profile, 180-day runs,
26 weeks). Weeks the memory job stayed at or above a level before first dropping below it:

| Level kept | A none | B natural | C enhanced | Bought by B | Bought by C |
|---|---|---|---|---|---|
| 0.8 | 12.3 | 16.6 | 19.9 | **+4.3 weeks** | **+7.6 weeks** |
| 0.7 | 15.6 | 19.5 | 21.9 | +3.9 | +6.3 |
| 0.6 | 18.0 | 21.2 | 23.8 | +3.2 | +5.8 |
| 0.5 | 19.8 | 23.4 | 25.0 | +3.6 | +5.2 |

So in the model the other hemisphere buys roughly **3-4 weeks** out of 26, and pushing it harder buys
**5-8 weeks**. Two cautions: the run ends at 26 weeks, so runs that never drop below a level are
counted as the whole run, which COMPRESSES the differences at the lower levels (they are floors, not
true waits); and this is simulated memory-job strength, not a patient's measured cognition. It is not
a claim that a person would keep their memory for four more weeks.

`R3-COMP-10` **Time bought after stroke-type damage, for comparison with `R3-COMP-9`** (2700 cases,
re-run with the same timing measure):

| Level kept | A none | B natural | C enhanced | Bought by B |
|---|---|---|---|---|
| 0.8 | 6.9 | 7.3 | 7.2 | +0.3 weeks |
| 0.7 | 9.1 | 10.8 | 11.7 | +1.7 |
| 0.6 | 13.1 | 14.3 | 14.7 | +1.1 |
| 0.5 | 14.1 | 15.9 | 15.8 | +1.8 |

The other hemisphere buys far LESS time after stroke-type damage (+0.3 to +1.8 weeks) than with the
Alzheimer's profile (+3.2 to +4.3), and pushing it harder adds almost nothing. The reason is in the
model's structure: a stroke destroys one area and its neighbours outright, so there is little left to
recruit, while tau spreads slowly through a network that is still largely alive. Retained FUNCTION
still ends far higher after a stroke (0.792 against 0.465): the stroke patient keeps more, but the
other side is not what is keeping it.

`R3-COMP-11` **The gradient test reproduced exactly.** The 2700-case stroke experiment was run twice,
on different days with different random seeds for the case order: r = +0.192 both times. This was not
planned as a replication, but it is one.

---

## 7. Still open

`R3-TODO-1` Whether the owner will apply for OASIS-3 or ADNI (`R3-DATA-2`).
`R3-TODO-2` The outcome measure for category B: our only real one is language, not movement.
`R3-TODO-3` Which existing results carry over and which must be re-run for the narrowed question.
`R3-TODO-4` Whether drug repurposing (the mentor's suggestion) is in this project or future work.
`R3-TODO-6` A movement outcome for category B is now downloading (19 + 16 + 14 stroke patients with Fugl-Meyer and ARAT scores), which would answer `R3-TODO-2`.
`R3-TODO-5` Fair date, proposal deadline, and whether a safety review must come first.
