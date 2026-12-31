"""The reference cohorts: the split must be honest, and the overlay must say what it means."""
import numpy as np
import pytest

from brain_model.reference import (N, Person, build_band, compare, load_band, person_split,
                                   profile_summary, save_band, twin_profile)


def fake_person(strength: float, seed: int = 0, damaged: tuple[int, ...] = ()) -> np.ndarray:
    """Signals for one person: each left area moves with its twin by `strength`, except damaged ones."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(200, N))
    ts = np.empty((200, 2 * N))
    for i in range(N):
        s = 0.0 if i in damaged else strength
        ts[:, i] = s * shared[:, i] + (1 - s) * rng.normal(size=200)
        ts[:, i + N] = s * shared[:, i] + (1 - s) * rng.normal(size=200)
    return ts


def people(n: int, strength: float, group: str, cohort: str, damaged=()) -> list[Person]:
    return [Person(id=f"{group}{i}", cohort=cohort, category="", group=group,
                   split=person_split(f"{group}{i}", cohort),
                   profile=twin_profile(fake_person(strength, i, damaged)))
            for i in range(n)]


def test_the_split_is_the_same_every_run():
    assert person_split("M2002", "stroke") == person_split("M2002", "stroke")
    assert person_split("M2002", "stroke") in ("train", "test")


def test_about_a_third_of_people_are_kept_back_for_testing():
    tags = [person_split(f"p{i}", "c") for i in range(2000)]
    assert 0.25 < tags.count("test") / len(tags) < 0.35


def test_a_strong_twin_pairing_shows_up_as_a_high_correlation():
    p = twin_profile(fake_person(0.9))
    assert len(p) == N
    assert profile_summary(p)["mean_twin_r"] > 0.5


def test_damaged_areas_sit_below_the_healthy_band():
    healthy = people(40, 0.85, "healthy", "healthy")
    band = build_band(healthy, "train")
    hurt = twin_profile(fake_person(0.85, 99, damaged=tuple(range(60))))
    out = compare(hurt, band, band)
    assert out["areas_below_healthy_band"] >= 40
    assert out["extent_percent"] > 20
    fine = compare(twin_profile(fake_person(0.85, 98)), band, band)
    assert fine["extent_percent"] < out["extent_percent"]


def test_the_band_is_built_from_the_training_half_only():
    group = people(40, 0.8, "healthy", "healthy")
    band = build_band(group, "train")
    assert band["n_people"] == sum(p.split == "train" for p in group)
    assert band["n_people"] < len(group)


def test_a_typical_person_is_near_the_middle_of_their_own_cohort():
    group = people(40, 0.8, "healthy", "healthy")
    band = build_band(group, "train")
    out = compare(band["p50"], band, band)
    assert abs(float(np.nanmean(out["z_per_area"]))) < 0.5
    assert out["correlation_with_cohort"] > 0.5


def test_measures_a_scan_could_not_make_stay_missing():
    ts = fake_person(0.8)
    ts[:, 5] = np.nan
    p = twin_profile(ts)
    assert not np.isfinite(p[5])
    assert profile_summary(p)["areas_measured"] == N - 1


def test_a_band_can_be_saved_and_read_back(tmp_path):
    band = build_band(people(30, 0.8, "healthy", "healthy"), "train")
    back = load_band(save_band(band, tmp_path / "b.npz"))
    assert back["n_people"] == band["n_people"]
    assert np.allclose(back["p50"], band["p50"], equal_nan=True)


def test_an_empty_split_is_refused_instead_of_guessed():
    with pytest.raises(ValueError):
        build_band([], "train")
