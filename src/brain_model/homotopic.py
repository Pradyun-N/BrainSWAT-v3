"""How strongly each brain area moves together with its twin on the other side ("homotopic" correlation).

Shared helpers for scripts/healthy_homotopic.py and scripts/arc_*.py. Order everywhere: 180 left areas, then the
same 180 right areas (the Glasser order of data/processed/hcp_brain.npz).

The volumetric Glasser atlas uses ONE number per area for both sides, so the side comes from the x coordinate.
Voxels within `gap` mm of the midline are dropped: a voxel there mixes signal from both hemispheres, which would
fake a high left-right correlation.
"""
import numpy as np

N = 180


def split_sides(labels: np.ndarray, affine: np.ndarray, gap: float = 3.0) -> np.ndarray:
    """1..180 (both sides) -> 1..180 left, 181..360 right, 0 elsewhere."""
    labels = np.asarray(labels).round().astype(np.int16)
    out = np.zeros_like(labels)
    ijk = np.argwhere(labels > 0)
    x = ijk @ affine[0, :3] + affine[0, 3]
    lab = labels[tuple(ijk.T)]
    val = np.where(x <= -gap, lab, np.where(x >= gap, lab + N, 0))
    out[tuple(ijk.T)] = val
    return out


def area_means(data: np.ndarray, labels: np.ndarray, min_voxels: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """data (x, y, z, time) -> (time, 360) mean signals and voxels used per area. Areas with too few voxels = nan."""
    keep = (labels > 0) & (data.std(axis=-1) > 0)
    lab = labels[keep].astype(int)
    vox = data[keep].astype(np.float64)
    count = np.bincount(lab, minlength=2 * N + 1)[1:]
    sums = np.zeros((2 * N + 1, data.shape[-1]))
    np.add.at(sums, lab, vox)
    ts = np.full((data.shape[-1], 2 * N), np.nan)
    ok = count >= min_voxels
    ts[:, ok] = (sums[1:][ok] / count[ok][:, None]).T
    return ts, count


def fisher_fc(ts: np.ndarray) -> np.ndarray:
    """(time, 360) -> Fisher-z correlation matrix; missing areas stay nan; diagonal 0."""
    z = ts - ts.mean(axis=0)
    sd = z.std(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = z / np.where(sd > 0, sd, np.nan)
    fc = np.arctanh(np.clip(z.T @ z / len(z), -0.999, 0.999))
    np.fill_diagonal(fc, 0.0)
    return fc


def twin(fc: np.ndarray) -> np.ndarray:
    """The 180 left-right twin values of one (or a stack of) 360 x 360 matrices."""
    i = np.arange(N)
    return fc[..., i, i + N]


def bootstrap_mean(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over people (axis 0) with a 95% interval from resampling people; nan = missing."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (w @ v) / (w @ ok.astype(float))
        m = v.sum(0) / ok.sum(0)
    return m, np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
