"""Reference cohorts: where a new patient sits among real people.

The tool needs to answer, for a patient who walks in today: is this brain like a healthy brain, or like
the brains of people who really have this disease, and how far along? To do that it keeps a REFERENCE
BAND for each cohort: the range of left-right twin correlation seen in real people, area by area, worked
out from the TRAINING half of the cohort only. A new patient is laid over the band, and we read off

  * how closely the patient's 180-area pattern follows the cohort's typical pattern (a correlation),
  * how many areas sit below the healthy band (the extent of the damage),
  * where the patient's overall twin correlation falls inside the band (a percentile).

Nothing here heals or predicts a cure. It only says where the patient sits among real people.

Order everywhere: 180 left areas, then the same 180 right areas (see homotopic.py).

Honesty rules kept here:
  * the band comes from TRAIN people only, so a patient in the TEST half is never compared with themselves;
  * the split is a hash of the person's id, so it is the same every run, on every machine, and does not
    depend on the order the files happen to be read in;
  * areas a scan could not measure stay missing (nan) instead of being filled in.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .homotopic import N, fisher_fc, twin

PCTS = (5, 10, 25, 50, 75, 90, 95)
TEST_FRACTION = 0.3
SPLIT_SEED = 7


# ---------------------------------------------------------------- features

def twin_profile(ts: np.ndarray) -> np.ndarray:
    """(time, 360) area signals -> the 180 left-right twin correlations, Fisher-z (missing areas nan)."""
    return twin(fisher_fc(np.asarray(ts, float)))


def profile_summary(profile: np.ndarray) -> dict:
    """Plain numbers about one person's profile, for the panel."""
    p = np.asarray(profile, float)
    ok = np.isfinite(p)
    return {"areas_measured": int(ok.sum()),
            "mean_twin_r": float(np.tanh(np.nanmean(p))) if ok.any() else float("nan"),
            "weakest_areas": [int(i) for i in np.argsort(np.where(ok, p, np.inf))[:10] if ok[i]]}


# ---------------------------------------------------------------- the split

def person_split(person_id: str, cohort: str = "", test_fraction: float = TEST_FRACTION,
                 seed: int = SPLIT_SEED) -> str:
    """"train" or "test" for one person, decided by a hash of their id: same answer every run."""
    h = hashlib.sha256(f"{seed}:{cohort}:{person_id}".encode()).digest()
    return "test" if int.from_bytes(h[:8], "big") / 2 ** 64 < test_fraction else "train"


# ---------------------------------------------------------------- people

@dataclass
class Person:
    """One real person in a reference cohort. `profile` is the 180 twin values; `score` is their clinical score."""
    id: str
    cohort: str
    category: str                      # "A" (detect then strengthen), "B" (restore the connection), "" = healthy
    group: str                         # e.g. "healthy", "stroke", "alzheimers"
    split: str                         # "train" or "test"
    profile: np.ndarray
    score: float | None = None
    score_name: str = ""
    extras: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "profile"}
        d.update(profile_summary(self.profile))
        d.pop("extras")
        d.update({f"x_{k}": v for k, v in self.extras.items()})
        return d


def load_fmri_people(folder: str | Path, cohort: str, group: str, category: str = "",
                     scores: dict[str, float] | None = None, score_name: str = "",
                     limit: int | None = None, min_minutes: float = 3.0,
                     max_fd: float = 0.5) -> list[Person]:
    """Read a folder of per-person .npz files (keys: ts, maybe lesion and meta) into reference people.

    The quality rules are the same ones scripts/arc_retention.py decided in advance, and none of them
    looks at the clinical score.
    """
    people: list[Person] = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            if "ts" not in d.files:
                continue
            ts = d["ts"]
            meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
            lesion = np.asarray(d["lesion"], float) if "lesion" in d.files else None
        pid = str(meta.get("id") or path.stem)
        if meta.get("minutes_clean", min_minutes) < min_minutes or meta.get("mean_fd", 0.0) > max_fd:
            continue
        profile = twin_profile(ts)
        if np.isfinite(profile).sum() < 90:          # fewer than half the twins measurable
            continue
        extras = {k: meta[k] for k in ("lesion_ml", "mean_fd", "minutes_clean") if k in meta}
        if lesion is not None:
            extras["lesion_areas"] = int((lesion > 0.5).sum())
        people.append(Person(id=pid, cohort=cohort, category=category, group=group,
                             split=person_split(pid, cohort), profile=profile,
                             score=None if scores is None else scores.get(pid),
                             score_name=score_name, extras=extras))
        if limit and len(people) >= limit:
            break
    return people


# ---------------------------------------------------------------- the band

def build_band(people: list[Person], split: str = "train") -> dict:
    """The reference band for a cohort: percentiles per area, worked out from one half of the people."""
    rows = [p.profile for p in people if split is None or p.split == split]
    if not rows:
        raise ValueError("no people in this split")
    x = np.vstack([np.asarray(r, float) for r in rows])
    with np.errstate(invalid="ignore"):
        pct = {f"p{q}": np.nanpercentile(x, q, axis=0) for q in PCTS}
        mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    band = {"n_people": int(len(rows)), "split": split, "areas": int(x.shape[1]),
            "measured_per_area": np.isfinite(x).sum(axis=0),
            "mean": mean, "sd": sd, **pct}
    band["mean_twin_r_per_person"] = np.array([np.nanmean(r) for r in x])
    return band


def band_percentile(value: float, column: np.ndarray, area: int) -> float:
    """Roughly where one value sits in the band for one area, 0-100, read off the stored percentiles."""
    xs = [column[f"p{q}"][area] for q in PCTS] if isinstance(column, dict) else None
    if xs is None or not np.isfinite(value) or not np.isfinite(xs).all():
        return float("nan")
    return float(np.interp(value, xs, PCTS))


def compare(profile: np.ndarray, band: dict, healthy_band: dict | None = None) -> dict:
    """Lay one person over a reference band. Returns the overlay the panel draws, and plain summary numbers."""
    p = np.asarray(profile, float)
    mean, sd = np.asarray(band["mean"], float), np.asarray(band["sd"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (p - mean) / np.where(sd > 0, sd, np.nan)
    ok = np.isfinite(p) & np.isfinite(mean)
    out = {"z_per_area": z,
           "band_median": np.asarray(band["p50"], float),
           "percentile_per_area": np.array([band_percentile(p[i], band, i) for i in range(len(p))]),
           "areas_compared": int(ok.sum())}
    out["correlation_with_cohort"] = (float(np.corrcoef(p[ok], mean[ok])[0, 1]) if ok.sum() > 10
                                      else float("nan"))
    out["mean_twin_r"] = float(np.tanh(np.nanmean(p)))
    out["cohort_mean_twin_r"] = float(np.tanh(np.nanmean(mean)))
    if healthy_band is not None:
        hmean = np.asarray(healthy_band["mean"], float)
        low = np.asarray(healthy_band["p10"], float)
        hok = np.isfinite(p) & np.isfinite(low)
        out["areas_below_healthy_band"] = int((p[hok] < low[hok]).sum())
        out["extent_percent"] = (100.0 * out["areas_below_healthy_band"] / max(int(hok.sum()), 1))
        out["correlation_with_healthy"] = (float(np.corrcoef(p[hok], hmean[hok])[0, 1])
                                           if hok.sum() > 10 else float("nan"))
        out["wellness_percentile"] = float(np.interp(
            np.nanmean(p), np.nanpercentile(healthy_band["mean_twin_r_per_person"], PCTS), PCTS))
    return out


# ---------------------------------------------------------------- saving

def save_band(band: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in band.items()})
    return path


def load_band(path: str | Path) -> dict:
    with np.load(path, allow_pickle=True) as d:
        band = {k: d[k] for k in d.files}
    for k in ("n_people", "areas"):
        if k in band:
            band[k] = int(band[k])
    if "split" in band:
        band["split"] = str(band["split"])
    return band
