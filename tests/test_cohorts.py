"""New disease cohorts: the right scans are downloaded, paired and labelled before anything is measured.

A mistake here would be invisible later: a drug session treated as a resting one, a T1 from the wrong
visit, or a patient counted as a control would all still produce a plausible-looking number.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fetch():
    return load("fetch_reference")


def test_only_the_placebo_scans_are_taken_from_the_drug_study(fetch):
    """ds007857 scanned people on a drug as well; those scans would differ for the wrong reason."""
    keep = fetch.mind_keep
    assert keep("ds007857/sub-mindb100/ses-placebo/func/sub-mindb100_ses-placebo_task-rest_bold.nii.gz")
    assert keep("ds007857/sub-mindb100/ses-placebo/anat/sub-mindb100_ses-placebo_T1w.nii.gz")
    assert not keep("ds007857/sub-mindb100/ses-drug/func/sub-mindb100_ses-drug_task-rest_bold.nii.gz")
    assert keep("ds007857/participants.tsv")                      # the tables always come
    assert not keep("ds007857/code/analysis.py")


def test_task_scans_are_not_mistaken_for_resting_ones(fetch):
    assert fetch.mnd_keep("ds005874/sub-01/ses-01/func/sub-01_task-rest_bold.nii.gz")
    assert not fetch.mnd_keep("ds005874/sub-01/ses-01/func/sub-01_task-food_bold.nii.gz")


def bids(tmp_path: Path, sessions: bool) -> Path:
    """A small pretend cohort on disk: two people, with or without session folders."""
    root = tmp_path / "cohort"
    root.mkdir(parents=True)
    (root / "participants.tsv").write_text("participant_id\tgroup\tmoca\nsub-01\tMCI\t24\nsub-02\tCN\t29\n")
    for sub in ("sub-01", "sub-02"):
        for ses in (("ses-placebo",) if sessions else ("",)):
            base = root / sub / ses if ses else root / sub
            (base / "func").mkdir(parents=True)
            (base / "anat").mkdir(parents=True)
            tag = f"_{ses}" if ses else ""
            (base / "func" / f"{sub}{tag}_task-rest_bold.nii.gz").write_bytes(b"0")
            (base / "anat" / f"{sub}{tag}_T1w.nii.gz").write_bytes(b"0")
    return root


def test_each_resting_scan_is_paired_with_its_own_anatomy(tmp_path, monkeypatch):
    mod = load("mnd_patients")
    for sessions in (True, False):
        root = bids(tmp_path / f"s{sessions}", sessions)
        monkeypatch.setitem(mod.COHORTS, "fake", {"root": str(root.relative_to(mod.ROOT))
                                                  if str(root).startswith(str(mod.ROOT)) else str(root),
                                                  "out": "external/fake_fc", "group": "group",
                                                  "note": "a pretend cohort", "extra": ("moca",)})
        mod.COHORTS["fake"]["root"] = str(root)        # absolute: the tmp folder is outside the project
        monkeypatch.setattr(mod, "ROOT", Path("/"))
        jobs = mod.plan("fake", all_sessions=True)
        assert len(jobs) == 2, "one job per resting scan"
        for j in jobs:
            assert j["t1"].name.startswith(j["sub"]), "the anatomy must belong to the same person"
            assert j["t1_same_session"]
        assert {j["group"] for j in jobs} == {"MCI", "CN"}
        assert {j["extra"]["moca"] for j in jobs} == {"24", "29"}


def test_a_patient_is_never_counted_as_a_control(tmp_path, monkeypatch):
    """The group in participants.tsv must survive the whole way to the reference people."""
    B = load("build_reference")
    folder = tmp_path / "mind_fc"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name, group, moca in (("sub-a", "CN", "29"), ("sub-b", "MCI", "23"), ("sub-c", "DAT", "")):
        ts = rng.normal(size=(200, 360))
        np.savez_compressed(folder / f"{name}.npz", ts=ts.astype(np.float32),
                            meta=json.dumps({"id": name, "group": group, "moca": moca,
                                             "minutes_clean": 5.0, "mean_fd": 0.1}))
    monkeypatch.setattr(B, "EXT", tmp_path)
    people = B.mind_people(None)
    by = {p.id: p for p in people}
    assert by["sub-a"].group == "cognitively_normal"
    assert by["sub-b"].group == "mild_cognitive_impairment"
    assert by["sub-c"].group == "dementia"
    assert by["sub-b"].score == 23 and by["sub-b"].score_name == "MoCA"
    assert by["sub-c"].score is None, "a missing score must stay missing, not become zero"


def test_every_cohort_in_the_pipeline_says_where_it_came_from():
    mod = load("mnd_patients")
    for name, spec in mod.COHORTS.items():
        assert spec["note"], f"{name} must say which dataset it is"
        assert spec["out"].startswith("external/"), "derived scans stay out of the repository"
