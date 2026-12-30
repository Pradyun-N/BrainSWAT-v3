# Brain SWAT v3 — requirements

**Status: a living draft.** This file collects the owner's requirements for the *new* project, started
2026-12-30 as a copy of `TwoHemisphereBrainModel2` (branch `brain-swat-v3`). The old project is untouched.

The older documents stay as history:
- `docs/requirements.md` — the original form (2026-11-21)
- `docs/project_requirements.md` — the broad all-diseases plan (2026-11-22, now superseded in scope)

Each point below has an ID so discussions can point to it. Points marked **(open)** still need a decision
from the owner. Nothing here is built yet unless it says so.

---

## 1. Disease groups are the backbone of the project

`R3-GRP-1` The project is organised by **disease group**, not by individual disease. The group decides the
question asked, the mechanism of restoring function, the metrics shown and the output produced.

`R3-GRP-2` **Group A — slow, detectable, the neurons themselves are degenerating.** Example: Alzheimer's.
- The work happens in two stages: **detect first**, then act.
- No new neurons are created. The mechanism is **repairing and strengthening existing neurons through
  stimulation**.
- Early stages only. Late-stage tissue loss is out of scope.

`R3-GRP-3` **Group B — sudden damage from an outside event, with no chance of early detection.** Examples:
stroke, motor/limb loss.
- The **nerve cell bodies are still alive**. What is broken is the **connection or fibre on the way to the
  limb or the hand**.
- The question is therefore **how to restore connectivity**, not how to regrow cells.

`R3-GRP-4` The research problem itself is written **per group**: each group gets its own question,
hypothesis, method and result. They are not merged into one claim.

`R3-GRP-5` **(open)** The exact conditions inside each group, and which single condition each group leads
with. The mentor advised one condition per group, with the rest named as future work.

`R3-GRP-6` **(open)** Group B requires a mechanism the model does not have: a **healthy cell body with a cut
output pathway**, and repair of that pathway driven by repeated activity. Today, damage only weakens an
area's own processing. This also has to be squared with the 2026-12-24 rule "retained function, not healing":
the proposal is that **repairing a cut connection is in scope, while regrowing dead tissue is not**.

---

## 2. The interface shows the groups first

`R3-UI-1` Keep the two-hemisphere 3D view as the centre of the tool.

`R3-UI-2` Add a **prominent panel, in large type, on the left of the view**, listing the disease groups.
The groups are the top-level navigation, above individual diseases.

`R3-UI-3` Each group shows **its own mechanism of restoring function**, and its own metrics and outputs.
Different groups legitimately show different information.

`R3-UI-4` One model and one simple interface. The groups are a way in, not separate applications.

`R3-UI-5` New functionality is added **inside a group**, so it is clear which group it serves.

---

## 3. Built for a real doctor to use

`R3-DOC-1` A doctor at the science fair must be able to navigate the tool unaided and reach a result.

`R3-DOC-2` The tool follows **what a doctor actually does** when diagnosing Alzheimer's or a motor neuron
disease, and shows where AI adds something at each step:

| Step | What the tool does |
|---|---|
| **Identify** | support the diagnosis |
| **Evaluate** | judge the situation and its severity |
| **Predict** | say what is likely to happen |
| **Recommend** | a treatment plan for restoring function |

`R3-DOC-3` **(open)** What a doctor is given at each step for each group: which inputs they can supply,
which numbers they see, and what the tool must never claim.

---

## 4. Rules carried over from the old project

`R3-KEEP-1` No claim to heal or cure. Output is how much function is **kept**, and how much of that the
other hemisphere supports. (See `R3-GRP-6` for the one proposed exception.)

`R3-KEEP-2` Every number needs a real, cited source. Assumptions are labelled and swept.

`R3-KEEP-3` There is always a control, the split brain first among them.

`R3-KEEP-4` Patient data and derived per-person data are never committed. `external/` stays out of git.

`R3-KEEP-5` Tests are updated and run with every change.

---

## 5. Still to be decided

`R3-TODO-1` Where this project lives on GitHub: a new repository, or a new branch of the existing one.

`R3-TODO-2` The outcome measure for each group, and which real patient data supports it. Today the only
real-patient result is **language kept after stroke**, in 163 people.

`R3-TODO-3` Which existing results carry over, and which have to be re-run for the narrowed question.

`R3-TODO-4` Whether the drug-repurposing idea raised by the mentor is part of this project or future work.

`R3-TODO-5` The fair date, the proposal deadline, and whether a safety review (SRC) must come first.

---

## Notes on this copy

- `external/` is a Windows junction to the old project's folder, so the 35 GB of scans are shared, not
  duplicated. Nothing in the new project writes to it.
- `data/` was copied, so the new project has its own brain map and never touches the old one.
- `results/` starts empty: results from the old project stay there.
- This copy has no Python environment of its own yet.
