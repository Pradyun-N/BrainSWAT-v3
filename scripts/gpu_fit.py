"""Refine the two-hemisphere model on the graphics card: which wiring and settings best match REAL left-right correlation?

    .venv-gpu\\Scripts\\python.exe scripts/gpu_fit.py --check    # same numbers as the project's own code? (must pass)
    .venv-gpu\\Scripts\\python.exe scripts/gpu_fit.py            # the full search (resumable)

The equation is the resting model of src/brain_model/simulation/rest.py, plus ONE new setting:
  mirror   strength of a direct link between twin areas (0 = only the fibres that diffusion MRI detected). Scans miss
           many callosal fibres to the outer cortex: 78 of the 180 left areas have no detected fibre at all.

Decided BEFORE looking at results:
  * Fitting score = average of four correlations with real data: left-left, right-right, left-right, and the pattern of
    the 180 twin pairs.
  * Fitted to people from 4/5 of the scanning sites, judged on the 1/5 left out, on fresh random noise. The HCP group
    (different people and scanners) is a second, separate test.
  * Controls: shuffled wiring (same number of links), and identical left/right settings.
Every reported score is recomputed in double precision on the processor. The graphics card only does the searching.
Output: results/gpu_fit/rows.jsonl, summary.md, best.json. configs/hcp.yaml is NOT changed.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402

from brain_model.simulation.fit import rewire_bipartite, rewire_symmetric  # noqa: E402
from brain_model.simulation.rest import rest_fc  # noqa: E402
from brain_model.utils.speed import full_speed  # noqa: E402

full_speed()   # also runs in every worker process, which imports this file again

N = 180
NAMES = ("leak_l", "gain_l", "noise_l", "leak_r", "gain_r", "noise_r", "strength", "mirror")
LO = np.array([.05, .2, .01, .05, .2, .01, 0., 0.])
HI = np.array([.6, 1.2, .15, .6, 1.2, .15, 1., 40.])
OUT = ROOT / "results" / "gpu_fit"


def norm(W):
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W, dtype=float), where=s > 0)


def wiring(kind: str) -> dict:
    z = np.load("data/processed/hcp_brain.npz")
    l, r, lr = z["sc_left"], z["sc_right"], z["sc_left_right"]
    if kind == "shuffled":
        rng = np.random.default_rng(42)
        l, r, lr = rewire_symmetric(l, rng), rewire_symmetric(r, rng), rewire_bipartite(lr, rng)
    return {"l": norm(l), "r": norm(r), "lr": lr, "unit": float(z["sc_left_right"][z["sc_left_right"] > 0].mean())}


def cpu_fc(w: dict, p: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """The project's own simulation (double precision) for one setting."""
    lr = w["lr"] + np.eye(N) * w["unit"] * p[7]
    return rest_fc(w["l"], w["r"], norm(lr), norm(lr.T), {k: np.array([p[i]]) for i, k in enumerate(NAMES[:7])}, noise)[0]


class Gpu:
    def __init__(self):
        import torch
        import torch_directml as dml
        ids = [i for i in range(dml.device_count()) if "6900" in dml.device_name(i)]
        if not ids:
            raise SystemExit("The RX 6900 XT was not found. Is the external GPU box plugged in and switched on?")
        self.t, self.dev, self.name = torch, dml.device(ids[0]), dml.device_name(ids[0]).strip("\0 ")

    def T(self, a):
        return self.t.tensor(np.asarray(a), dtype=self.t.float32, device=self.dev)

    def corr(self, w: dict, P: np.ndarray, noise: np.ndarray, tau=10.0, burn=500, every=5) -> np.ndarray:
        """(settings, 360, 360) correlations. Same steps as rest_fc."""
        t, T, k = self.t, self.T, len(P)
        O = np.zeros((N, N))
        W = T(np.block([[w["l"], O], [O, w["r"]]]).T)
        C = T(np.block([[O, w["lr"]], [w["lr"].T, O]]).T)
        rows = np.r_[w["lr"].sum(1), w["lr"].sum(0)]
        side = lambda i: T(np.repeat(np.stack([P[:, i], P[:, i + 3]], 1), N, axis=1))  # noqa: E731
        leak, gain, nz = side(0), side(1), side(2)
        m = P[:, 7:8] * w["unit"]
        tot = rows[None] + m
        scale = T(np.where(tot > 0, P[:, 6:7] / np.where(tot > 0, tot, 1), 0))
        m = T(m)
        E = T(np.concatenate([noise[0], noise[1]], 1))
        x = t.zeros(k, 2 * N, device=self.dev)
        b1 = b2 = off = None
        S, M, buf, n, a = t.zeros(k, 2 * N, 2 * N, device=self.dev), t.zeros(k, 2 * N, device=self.dev), [], 0, 1 / tau

        def flush():
            nonlocal S, M, off, n, buf
            B = t.stack(buf, 1)
            if off is None:          # subtract a rough mean first: keeps single precision accurate
                off = B.mean(1)
            B = B - off[:, None, :]
            S, M, n, buf = S + t.bmm(B.transpose(1, 2), B), M + B.sum(1), n + B.shape[1], []

        for s in range(noise.shape[1]):
            twin = t.cat([x[:, N:], x[:, :N]], 1)
            x = (1 - leak) * x + leak * t.tanh(gain * (x @ W) + scale * (x @ C + m * twin) + nz * E[s])
            if b1 is None:
                b1, b2 = x.clone(), x.clone()
            b1 = b1 + a * (x - b1)
            b2 = b2 + a * (b1 - b2)
            if s >= burn and (s - burn) % every == 0:
                buf.append(b2)
                if len(buf) == 50:
                    flush()
        if buf:
            flush()
        S, M = S.cpu().numpy().astype(float) / n, M.cpu().numpy().astype(float) / n
        cov = S - M[:, :, None] * M[:, None, :]
        sd = np.sqrt(np.maximum(np.einsum("kii->ki", cov), 1e-30))
        return cov / (sd[:, :, None] * sd[:, None, :])


IU = np.triu_indices(N, 1)


def parts(F: np.ndarray) -> list[np.ndarray]:
    i = np.arange(N)
    return [F[..., :N, :N][..., IU[0], IU[1]], F[..., N:, N:][..., IU[0], IU[1]],
            F[..., :N, N:].reshape(*F.shape[:-2], -1), F[..., i, i + N]]


def scores(F: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(settings, 4): left-left, right-right, left-right, twins. F, target = Fisher-z matrices."""
    out = []
    for a, b in zip(parts(F), parts(target)):
        ok = np.isfinite(b)
        a, b = a[..., ok] - a[..., ok].mean(-1, keepdims=True), b[ok] - b[ok].mean()
        out.append((a @ b) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum() + 1e-30))
    return np.nan_to_num(np.stack(out, -1), nan=-1.0)


def zf(r):
    return np.arctanh(np.clip(r, -0.999, 0.999))


VARIANTS = {  # name: (wiring, separate left/right settings, twin link allowed)
    "fibres only, same settings": ("real", False, False),
    "fibres only, left/right settings": ("real", True, False),
    "fibres + twin link, same settings": ("real", False, True),
    "fibres + twin link, left/right settings": ("real", True, True),
    "shuffled wiring + twin link (control)": ("shuffled", True, True),
}


def tidy(P, separate, mirror):
    P = np.clip(P, LO, HI)
    if not separate:
        P[:, 3:6] = P[:, 0:3]
    if not mirror:
        P[:, 7] = 0
    return P


def search(g: Gpu, w, target, rng, separate, mirror, first, rounds, batch, steps):
    """Random start, then repeated narrowing around the best settings (cross-entropy search).

    Settings near the edge of stability can match real data by luck for ONE run of random noise. So every round uses new
    noise, and the winner is the setting with the best AVERAGE over six more noise runs."""
    def ev(P, n):
        N_ = rng.normal(size=(2, n, N))
        return np.concatenate([scores(zf(g.corr(w, P[i:i + batch], N_)), target).mean(1) for i in range(0, len(P), batch)])
    P = tidy(LO + (HI - LO) * rng.random((first, 8)), separate, mirror)
    top = P[np.argsort(-ev(P, steps // 2))[:96]]
    kept = [top[:32]]
    for _ in range(rounds):
        mu, sd = top.mean(0), top.std(0) + 0.01 * (HI - LO)
        Q = tidy(np.where(rng.random((batch, 1)) < .5, mu, top[rng.integers(0, len(top), batch)]) + rng.normal(size=(batch, 8)) * sd,
                 separate, mirror)
        top = Q[np.argsort(-(ev(Q, steps) + ev(Q, steps)))[:64]]
        kept.append(np.r_[top[:12], tidy(top.mean(0)[None], separate, mirror)])
    K = np.concatenate(kept)
    s = np.mean([ev(K, steps) for _ in range(6)], axis=0)
    return K[np.argmax(s)], float(s.max()), first + rounds * batch


def check(g: Gpu) -> int:
    rng = np.random.default_rng(3)
    w, noise = wiring("real"), rng.normal(size=(2, 3000, N))
    P = LO + (HI - LO) * rng.random((24, 8))
    P[:4, 7] = 0
    t0 = time.time()
    a = g.corr(w, P, noise)
    t1 = time.time()
    b = np.stack([np.tanh(cpu_fc(w, p, noise)) for p in P])
    iu = np.triu_indices(2 * N, 1)
    d = np.abs(np.clip(a, -.999, .999) - b)[:, iu[0], iu[1]]
    print(f"{g.name}: {t1 - t0:.1f} s; biggest difference from the project's code: {d.max():.5f}; typical {np.median(d):.6f}")
    print("per setting:", d.max(1).round(5).tolist())
    ok = d.max() < 0.01
    print("CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    g = Gpu()
    bad = check(g)
    if bad or args.check:
        return bad
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    first, rounds, batch, steps, reps = (1024, 4, 256, 4000, 1) if args.quick else (4096, 12, 512, 8000, args.repeats)
    h = np.load("results/homotopic/healthy_fc.npz", allow_pickle=True)
    hcp = np.load("data/processed/hcp_brain.npz")["fc"]
    n_site, fc_site = h["site_n"].astype(float), h["site_fc"].astype(float)
    fold = np.random.default_rng(0).permutation(len(n_site)) % 5
    pool = lambda m: np.ma.average(np.ma.masked_invalid(fc_site[m]), axis=0, weights=np.broadcast_to(  # noqa: E731
        n_site[m][:, None, None], fc_site[m].shape)).filled(np.nan)
    log = out / "rows.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    have = {(r["variant"], r["fold"], r["repeat"]) for r in rows}
    wires = {k: wiring(k) for k in ("real", "shuffled")}
    for rep in range(reps):
        for f in range(1 if args.quick else 5):
            train, test = pool(fold != f), pool(fold == f)
            for vi, (name, (kind, sep, mir)) in enumerate(VARIANTS.items()):
                if (name, f, rep) in have:
                    continue
                t0, w = time.time(), wires[kind]
                rng = np.random.default_rng([rep, f, vi])
                p, s, tried = search(g, w, train, rng, sep, mir, first, rounds, batch, steps)
                fcs = [cpu_fc(w, p, np.random.default_rng([1234, rep, f, k]).normal(size=(2, 12000, N))) for k in range(4)]
                mean = lambda tg: np.mean([scores(x, tg) for x in fcs], axis=0).tolist()  # noqa: E731
                fc = np.mean(fcs, axis=0)
                row = {"variant": name, "fold": f, "repeat": rep, "params": dict(zip(NAMES, p.round(5).tolist())),
                       "train": s, "heldout": mean(test), "hcp": mean(hcp),
                       "model_twin_r": float(np.tanh(parts(fc)[3]).mean()), "real_twin_r": float(np.tanh(np.nanmean(parts(test)[3]))),
                       "tried": tried, "seconds": round(time.time() - t0)}
                rows.append(row)
                with open(log, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"{name} | fold {f} rep {rep} | train {s:.3f} held-out {np.mean(row['heldout']):.3f} "
                      f"HCP {np.mean(row['hcp']):.3f} | {row['seconds']} s", flush=True)
    report(rows, wires, h, hcp, out, g.name)
    return 0


def report(rows, wires, h, hcp, out, gpu):
    lines = ["# Refining the model on real left-right correlation", "",
             f"Search on the {gpu}; {sum(r['tried'] for r in rows):,} settings tried. Scores are correlations with real scans",
             "(1 = perfect), on scanning sites the search never saw and on new random noise.", "",
             "| Model | Held-out sites | ± between folds | Left-right part | Twin pattern | HCP group | Twin r: model / real |",
             "|---|---|---|---|---|---|---|"]
    best, table = None, {}
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        H = np.array([r["heldout"] for r in rs])
        per_fold = [np.mean([np.mean(r["heldout"]) for r in rs if r["fold"] == f]) for f in sorted({r["fold"] for r in rs})]
        table[v] = {"heldout": float(H.mean()), "per_fold": per_fold}
        lines.append(f"| {v} | {H.mean():.3f} | {np.std(per_fold):.3f} | {H[:, 2].mean():.3f} | {H[:, 3].mean():.3f} | "
                     f"{np.mean([r['hcp'] for r in rs]):.3f} | {np.mean([r['model_twin_r'] for r in rs]):.2f} / "
                     f"{np.mean([r['real_twin_r'] for r in rs]):.2f} |")
        if "control" not in v and (best is None or table[v]["heldout"] > table[best]["heldout"] + 0.005):
            best = v                       # a more complex model must win by a real margin
    P = np.array([list(r["params"].values()) for r in rows if r["variant"] == best])
    top = max((r for r in rows if r["variant"] == best), key=lambda r: r["train"])
    # the wiring alone, for scale
    z = np.load("data/processed/hcp_brain.npz")
    sc = np.block([[z["sc_left"], z["sc_left_right"]], [z["sc_left_right"].T, z["sc_right"]]])
    alone = scores(sc[None], h["fc"].astype(float))[0]
    lines += ["", f"Chosen model: **{best}** (a more complex model is only chosen if it wins by more than 0.005).", "",
              f"For scale, the raw fibre map with no simulation scores {alone.mean():.3f}.", "",
              "How firmly are the settings pinned down? (middle value and range over all repeats)", "", "| Setting | Middle | Range |", "|---|---|---|"]
    lines += [f"| {k} | {np.median(P[:, i]):.3f} | {P[:, i].min():.3f} to {P[:, i].max():.3f} |" for i, k in enumerate(NAMES)]
    lines += ["", "A wide range means many settings fit equally well, so that number should not be read as a fact about the brain.",
              "These are group averages at rest: a better match does not prove that the mechanism is right."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "best.json").write_text(json.dumps({"variant": best, "params": top["params"], "unit": wires["real"]["unit"],
                                               "scores": table}, indent=1))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    sys.exit(main())
