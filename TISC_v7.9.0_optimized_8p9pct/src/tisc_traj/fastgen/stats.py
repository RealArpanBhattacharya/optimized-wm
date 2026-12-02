"""TORCH-FREE SUMMARIES for fastgen results (numpy only; runs on the laptop and is unit-tested there,
`tests/test_stats.py`).

Rollout-length bookkeeping. A batch of B samples runs in LOCKSTEP: row r is computed for every
sample, and the loop stops when the last sample ends. With P teacher-forced prefix rows, sample i
occupies P + T_i rows (T_i = its sampled length; a non-terminating sample hits h_cap).

  lockstep work   B * (P + max_i T_i)          sample-rows computed today
  compact work    sum_i (P + T_i)              if finished samples are dropped every row
  bucket work     sum_r bucket(alive(r))       if dropped only at power-of-two batch sizes
                                              (one CUDA graph per size), alive(r) = #{i: P+T_i > r}
  kv_rows         sum_i sum_{r < P+T_i} r      cached rows READ by the time blocks (one pass/row);
                                              x bytes-per-row gives the KV traffic
"""
from __future__ import annotations

import numpy as np

PREFIX = 5


def _bucket(a: np.ndarray, floor: int = 8) -> np.ndarray:
    """Smallest power of two >= a (>= floor); 0 stays 0."""
    a = np.asarray(a, dtype=np.int64)
    b = np.maximum(floor, 2 ** np.ceil(np.log2(np.maximum(a, 1))).astype(np.int64))
    return np.where(a > 0, b, 0)


def work(T, P: int = PREFIX) -> dict:
    L = np.asarray(T, dtype=np.int64) + P
    B, Lmax = len(L), int(L.max())
    alive = (L[None, :] > np.arange(Lmax)[:, None]).sum(1)            # [Lmax]
    lock = B * Lmax
    comp = int(L.sum())
    buck = int(_bucket(alive).sum())
    return {"B": B, "rows_serial": Lmax, "lockstep": int(lock), "compact": comp, "bucket": buck,
            "lockstep_over_compact": round(lock / comp, 3), "bucket_over_compact": round(buck / comp, 3),
            "kv_rows": int((L * (L - 1) // 2).sum())}


def describe(T) -> dict:
    T = np.asarray(T, dtype=np.float64)
    q = np.percentile(T, [50, 90, 99])
    return {"mean": round(float(T.mean()), 2), "p50": float(q[0]), "p90": float(q[1]),
            "p99": float(q[2]), "max": int(T.max())}


def summarise_stage0(rep: dict) -> dict:
    out: dict = {}
    sw = rep.get("sweep") or {}
    if sw:
        out["env"] = sw.get("env")
        best = [r for r in sw.get("sweep", []) if "wall_s" in r]
        out["batch_sweep"] = [{k: r[k] for k in ("B", "seed", "wall_s", "rows", "ms_per_row",
                                                  "rollouts_per_s", "peak_gb")} for r in best]
        out["passes"] = [{k: r.get(k) for k in ("mode", "B", "n_cached", "ms_per_pass", "us_per_sample",
                                                 "host_ms_per_pass", "skipped", "error") if r.get(k) is not None}
                         for r in sw.get("passes", [])]
        out["profile"] = [{k: p[k] for k in ("B", "rows", "ms_per_row", "gpu_busy_frac", "kernels_per_row",
                                              "gpu_ms_per_row_by_class")} for p in sw.get("profile", [])]
    plays = [p for part in rep.get("lengths", []) for p in part["plays"]]
    if plays:
        per = []
        for p in plays:
            T = np.asarray(p["T_hat"])
            w = work(T)
            per.append({"i": p["i"], "T_true": p["T_true"], **{f"T_{k}": v for k, v in describe(T).items()},
                        "nonterm": int(np.sum(p["nonterm"])), "rows_serial": w["rows_serial"],
                        "lockstep_over_compact": w["lockstep_over_compact"],
                        "bucket_over_compact": w["bucket_over_compact"],
                        "wall_1000_today_s": p["wall_n_s"]})
        allT = np.concatenate([np.asarray(p["T_hat"]) for p in plays])
        ws = [work(p["T_hat"]) for p in plays]
        out["lengths"] = {
            "n_plays": len(plays), "n_per_play": len(plays[0]["T_hat"]),
            "pooled_T": describe(allT),
            "nonterm_rate": round(float(np.mean(np.concatenate([p["nonterm"] for p in plays]))), 5),
            "rows_serial_per_play": describe([w["rows_serial"] for w in ws]),
            "mean_sample_rows": round(float(np.mean([w["compact"] / w["B"] for w in ws])), 2),
            "lockstep_over_compact_mean": round(float(np.mean([w["lockstep_over_compact"] for w in ws])), 3),
            "bucket_over_compact_mean": round(float(np.mean([w["bucket_over_compact"] for w in ws])), 3),
            "kv_rows_per_sample_mean": round(float(np.mean([w["kv_rows"] / w["B"] for w in ws])), 1),
            "wall_1000_today_s": describe([p["wall_n_s"] for p in plays]),
            "per_play": per}
    return out


# ------------------------------------------------------------------ stage 2: distribution comparison
FRAMES = (10, 20, 40)          # positions compared at 1 / 2 / 4 s after the snap (frozen after the end)
N_TERM, N_EVENT = 10, 15


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    return float(0.5 * np.abs(p - q).sum())


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.union1d(a, b)
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def rollout_summary(T, term, event, pos_frames) -> dict:
    """Arrays from ONE set of rollouts of ONE play -> the compact sufficient statistics.
    T [n], term [n], event [n, h] (-1 past the end, 0 = NONE), pos_frames [n, F, A, 2]."""
    T, term, event = np.asarray(T), np.asarray(term), np.asarray(event)
    ev = event[event > 0]
    pf = np.asarray(pos_frames, dtype=np.float64)
    return {"T": T.astype(int).tolist(),
            "term_hist": np.bincount(term, minlength=N_TERM).tolist(),
            "event_hist": np.bincount(ev, minlength=N_EVENT).tolist(),
            "events_per_rollout": float((event > 0).sum(1).mean()),
            "pos_mean": pf.mean(0).tolist(),                                   # [F, A, 2]
            "pos_spread": np.sqrt(pf.var(0).sum(-1)).tolist()}                 # [F, A]


def compare(a: dict, b: dict) -> dict:
    """Two `rollout_summary`s of the same play -> distances (all >= 0, 0 = identical)."""
    ma, mb = np.asarray(a["pos_mean"]), np.asarray(b["pos_mean"])
    sa, sb = np.asarray(a["pos_spread"]), np.asarray(b["pos_spread"])
    out = {"term_tv": _tv(np.asarray(a["term_hist"], float), np.asarray(b["term_hist"], float)),
           "len_ks": _ks(np.asarray(a["T"]), np.asarray(b["T"])),
           "len_mean_abs": abs(float(np.mean(a["T"]) - np.mean(b["T"]))),
           "event_tv": _tv(np.asarray(a["event_hist"], float), np.asarray(b["event_hist"], float)),
           "events_per_rollout_abs": abs(a["events_per_rollout"] - b["events_per_rollout"])}
    for i, f in enumerate(FRAMES):
        out[f"pos_mean_yd_f{f}"] = float(np.linalg.norm(ma[i] - mb[i], axis=-1).mean())
        out[f"pos_spread_abs_f{f}"] = float(np.abs(sa[i] - sb[i]).mean())
    return out


def gate_stage2(per_play: list[dict], ratio: float = 1.25) -> dict:
    """per_play: [{"AB": compare(A, B), "AC": ..., "BC": ...}] with A, B = reference (fp32, two seed
    sets) and C = fast. PASS per metric iff mean(AC) and mean(BC) <= ratio * mean(AB)."""
    keys = list(per_play[0]["AB"].keys())
    res = {}
    for k in keys:
        ab = float(np.mean([p["AB"][k] for p in per_play]))
        ac = float(np.mean([p["AC"][k] for p in per_play]))
        bc = float(np.mean([p["BC"][k] for p in per_play]))
        res[k] = {"floor_AB": round(ab, 5), "fast_AC": round(ac, 5), "fast_BC": round(bc, 5),
                  "ratio": round(max(ac, bc) / max(ab, 1e-12), 3), "pass": max(ac, bc) <= ratio * ab}
    return {"ratio_limit": ratio, "all_pass": all(v["pass"] for v in res.values()), "metrics": res}


# ------------------------------------------------------------------ the distribution gate, v2
SIGNED = {"len_mean": lambda s: float(np.mean(s["T"])),
          "events_per_rollout": lambda s: float(s["events_per_rollout"])}


def _holm(p: dict, alpha: float) -> dict:
    """Holm step-down: name -> rejected? (family-wise error <= alpha under any dependence)."""
    order = sorted(p, key=p.get)
    rej, m = {}, len(order)
    stop = False
    for j, k in enumerate(order):
        stop = stop or p[k] > alpha / (m - j)
        rej[k] = not stop
    return rej


def gate_v2(plays: list[dict], ref=("R1", "R2"), cand: str = "C", alpha: float = 0.05,
            n_perm: int = 20_000, seed: int = 0) -> dict:
    """THE DISTRIBUTION GATE (replaces `gate_stage2`'s ratio-vs-one-floor rule). plays: [{"i", "R1": summary,
    "R2": summary, "C": summary}] with R1, R2 = two runs of the EXACT engine and C = the candidate, every
    run with its OWN seed per play (shared seeds across plays make plays dependent and void the test).

    H0: for every play, the candidate's futures have the exact engine's distribution. Then the three runs
    of a play are EXCHANGEABLE, and the candidate label is equally likely to sit on any of them. The test
    re-draws that label independently per play (Monte Carlo over 3^n assignments): an exact permutation
    test, no normality or shape assumption, valid because plays are independent.
      excess-distance tests (11 `compare` metrics, one-sided): per play x = mean(d(C,R1), d(C,R2)) - d(R1,R2)
          -- catches ANY difference the metric sees, including play-specific ones;
      signed tests (mean length, events per future; two-sided): per play y = m(C) - mean(m(R1), m(R2))
          -- more power against a systematic shift.
    FAIL iff any test is rejected by Holm at family-wise `alpha` (a correct engine fails <= alpha of the
    time). A difference test passes what it cannot detect: `mde` is the shift each signed test detects
    with 80% power at the Bonferroni level (a conservative bound for Holm)."""
    from statistics import NormalDist
    rng = np.random.default_rng(seed)
    n = len(plays)
    roles = rng.integers(0, 3, size=(n_perm, n))                       # candidate label per play per draw
    rows = np.arange(n)[None, :]
    arms = [[p[cand], p[ref[0]], p[ref[1]]] for p in plays]

    def perm_p(X: np.ndarray, two_sided: bool) -> tuple[float, float, float]:
        obs = float(X[:, 0].sum())
        null = X[rows, roles].sum(1)
        hit = np.abs(null) >= abs(obs) - 1e-12 if two_sided else null >= obs - 1e-12
        return (1 + int(hit.sum())) / (1 + n_perm), obs / n, float(null.std()) / n

    p, out = {}, {"excess": {}, "signed": {}}
    keys = list(compare(arms[0][0], arms[0][1]).keys())
    D = [{(a, b): compare(r[a], r[b]) for a, b in ((0, 1), (0, 2), (1, 2))} for r in arms]
    for k in keys:
        X = np.array([[(d[0, 1][k] + d[0, 2][k]) / 2 - d[1, 2][k],
                       (d[0, 1][k] + d[1, 2][k]) / 2 - d[0, 2][k],
                       (d[0, 2][k] + d[1, 2][k]) / 2 - d[0, 1][k]] for d in D])
        pk, est, se = perm_p(X, two_sided=False)
        floor = float(np.mean([d[1, 2][k] for d in D]))
        cand_d = float(np.mean([(d[0, 1][k] + d[0, 2][k]) / 2 for d in D]))
        p[k] = pk
        out["excess"][k] = {"p": round(pk, 5), "excess": est, "se_null": se, "cand_dist": cand_d, "floor_dist": floor,
                            "ratio": round(cand_d / max(floor, 1e-12), 3)}
    m_tests = len(keys) + len(SIGNED)
    z = NormalDist().inv_cdf(1 - alpha / m_tests / 2) + NormalDist().inv_cdf(0.8)
    for k, f in SIGNED.items():
        v = np.array([[f(a) for a in r] for r in arms])                 # [n, 3]: C, R1, R2
        Y = v - (v.sum(1, keepdims=True) - v) / 2
        pk, est, se = perm_p(Y, two_sided=True)
        p[k] = pk
        out["signed"][k] = {"p": round(pk, 5), "cand_minus_ref": est, "se_null": se, "mde": z * se,
                            "ref_mean": float(v[:, 1:].mean())}
    rej = _holm(p, alpha)
    for grp in ("excess", "signed"):
        for k, r in out[grp].items():
            r["pass"] = not rej[k]
    out.update({"version": 2, "n_plays": n, "alpha_familywise": alpha, "n_tests": m_tests, "n_perm": n_perm,
                "all_pass": not any(rej.values()), "failed": sorted(k for k, v in rej.items() if v)})
    return out


def diagnose_lengths(plays: list[dict]) -> dict:
    """plays: [{"arms": {"A".."F": rollout_summary}}]. Signed per-play mean-length differences,
    pooled: mean, SE over plays, t. Floors: A-B (exact vs exact), C-D (fast vs fast)."""
    mT = {k: np.array([np.mean(p["arms"][k]["T"]) for p in plays]) for k in plays[0]["arms"]}
    ref = (mT["A"] + mT["B"]) / 2
    pairs = {"A-B": mT["A"] - mT["B"], "C-D": mT["C"] - mT["D"],
             "bf16(C,D)-exact(A,B)": (mT["C"] + mT["D"]) / 2 - ref, "fp32fast(F)-exact(A,B)": mT["F"] - ref,
             "bf16(C,D)-fp32fast(F)": (mT["C"] + mT["D"]) / 2 - mT["F"]}
    out = {}
    for k, d in pairs.items():
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out[k] = {"mean": round(float(d.mean()), 4), "se": round(se, 4), "t": round(float(d.mean()) / max(se, 1e-12), 2),
                  "mean_abs": round(float(np.abs(d).mean()), 4)}
    out["T_mean_ref"] = round(float(ref.mean()), 3)
    return out
