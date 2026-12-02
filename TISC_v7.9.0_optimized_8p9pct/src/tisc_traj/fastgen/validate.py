"""STAGE 2 GATES (GPU, Modal). The fast engine changes numerics (bf16) and the RNG (hashed uniforms),
so it is validated STATISTICALLY against the stage-1 exact engine (fp32, bit-identical to the product
loop -- `parity.py`). Pre-registered (AGENT.md §3 2026-11-18 (fastgen); report of stage 1):

  A  TEACHER FORCING, all val plays: per-head mean KL(fp32 || bf16) of the next-step distributions
     (player, ball, event, terminal) <= 0.005 nats; mean hazard of the fast path within 0.5% of the
     exact path; the exact path's hazard reproduces the model line's 0.019011592 (a check on the
     scorer itself). CE vs the true targets reported for both.
  B  ROLLOUT DISTRIBUTIONS, 20 val plays x 1,000 (stage 0's seeded play set): reference A and B =
     exact engine at two seed sets (the noise floor), C = fast engine. Ending TV, length KS / mean,
     event-mix TV, events per rollout, per-agent position mean and spread at frames 10 / 20 / 40:
     PASS iff mean(AC) and mean(BC) <= 1.25 x mean(AB) on every metric (`stats.gate_stage2`).
  C  FORCING AND DETERMINISM on the fast path: true route reproduced exactly; forced catch lands
     with a throw before and POST_CATCH after; forced ending exact; no leakage before an edit;
     a no-edit per-sample history replay reproduces its parent; same seed twice = identical.
     Findings (not gated): does sample k's future depend on its batch (batch size / companions)?
  D  SPEED: exact vs fast, ms/row at B 1 / 64 / 256 / 500, and wall for 1,000 futures of one play.
  +  RNG: torch `sampling.uniforms` == numpy `uniforms_np` bit for bit.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

PLAY_SEED, N_PLAYS = 0, 20
N_VAL = 3009


def _load(model_dir, data_dir):
    from fastgen import bench_baseline as BB
    from fastgen import engine as EN
    from fastgen import fast as FA
    rt, env = BB.load(model_dir, data_dir)
    return rt, env, EN.Engine(rt.model, rt.cb), FA.FastEngine(rt.model, rt.cb)


def play_ids() -> list[int]:
    return sorted(int(i) for i in np.random.default_rng(PLAY_SEED).choice(N_VAL, N_PLAYS, replace=False))


# ============================================================================ A: teacher forcing
def _tf_scores(kind, eng, fe, batch, hist, T: int):
    """Teacher-forced next-step logits for every row of plays that all have length T.
    kind 'exact' (Engine, fp32) | 'fast' (FastEngine). -> per-row log-prob tensors."""
    import torch
    m = eng.m
    V = eng.V
    dev = eng.dev
    B = batch["role_id"].shape[0]
    E, P = m.n_emit, int(m.cfg.prefix_len or 0)
    role_id, side_id, ctx = (batch[k].to(dev) for k in ("role_id", "side_id", "ctx"))
    K = eng.consts(role_id, side_id, ctx)
    h_tok, h_ok, h_pos, h_ev, h_ph = (hist[k].to(dev) for k in ("tokens", "ok", "pos", "event", "phase"))
    h_tok, h_ok, h_ev, h_ph, h_pos = h_tok.long(), h_ok.bool(), h_ev.long(), h_ph.long(), h_pos.float()
    pt, pok, ppos = batch["pre_tokens"].to(dev).long(), batch["pre_ok"].to(dev).bool(), batch["pre_pos"].to(dev).float()
    nxt_pos = torch.cat([ppos[:, 1:], h_pos[:, :1]], 1)
    cache = m.new_cache(B, T + P, dev, torch.float32) if kind == "exact" else fe.new_cache(B, T + P)
    none = torch.full((B,), V.EVENT_NONE, dtype=torch.long, device=dev)
    start = torch.full((B,), V.PHASE_START, dtype=torch.long, device=dev)
    ones = torch.ones(B, dtype=torch.bool, device=dev)

    def hp(i):
        i = max(i, 0)
        return ppos[:, i] if i < P else h_pos[:, i - P]

    for k in range(P):
        row = {"tokens_prev": pt[:, k - 1] if k else torch.zeros_like(pt[:, 0]),
               "prev_ok": pok[:, k - 1] if k else torch.zeros_like(pok[:, 0]),
               "pos_now": ppos[:, k], "pos_prev": ppos[:, max(k - 1, 0)], "pos_prev2": ppos[:, max(k - 2, 0)],
               "emit_tokens": pt[:, k], "emit_ok": pok[:, k], "emit_filled": torch.ones_like(pok[:, k]),
               "emit_pos": nxt_pos[:, k], "role_id": role_id, "side_id": side_id, "ctx": ctx,
               "phase_now": start, "event_prev": none, "emit_event": none, "emit_phase": start,
               "emit_phase_filled": ones}
        if kind == "exact":
            eng.trunk(row, K, row_idx=k, cache=cache)
            m.commit_row(cache)
        else:
            fe.trunk(fe.grid_input(row, K, k), cache, k, B)
    out = {"player": [], "ball": [], "event": [], "terminal": []}
    prev_tok, prev_ok = pt[:, P - 1], pok[:, P - 1]
    for r in range(T):
        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": h_pos[:, r], "pos_prev": hp(P + r - 1),
               "pos_prev2": hp(P + r - 2), "role_id": role_id, "side_id": side_id, "ctx": ctx,
               "phase_now": h_ph[:, r], "event_prev": h_ev[:, r - 1] if r else none,
               "emit_tokens": torch.zeros_like(h_tok[:, r]), "emit_ok": torch.zeros_like(h_ok[:, r]),
               "emit_pos": h_pos[:, r].clone(), "emit_event": none, "emit_phase": h_ph[:, r],
               "emit_phase_filled": torch.zeros_like(ones)}
        full = dict(row, emit_tokens=h_tok[:, r], emit_ok=h_ok[:, r], emit_filled=torch.ones_like(h_ok[:, r]),
                    emit_pos=h_pos[:, r + 1], emit_event=h_ev[:, r], emit_phase=h_ph[:, r + 1],
                    emit_phase_filled=ones)
        if kind == "exact":
            x_pre, pf = eng.trunk(row, K, row_idx=P + r, cache=cache)
            lg = eng.tail(x_pre, eng.emission(row, K), pf, 0)
            lt = eng.tail(x_pre, eng.emission(full, K), pf, len(eng.groups))["terminal"][:, 0]
            m.commit_row(cache)
            pl, bl, el = lg["player"][:, 0], lg["ball"][:, 0], lg["event"][:, 0]
        else:
            x_pre = fe.trunk(fe.grid_input(row, K, P + r), cache, P + r, B)
            x_out, saved = fe.last(x_pre, B)
            hd = fe.heads(x_out)
            lt = fe.readout(x_pre, saved, eng.emission(full, K), B)
            pl, bl, el = hd["player"], hd["ball"], hd["event"]
        for k_, v_ in (("player", pl), ("ball", bl), ("event", el), ("terminal", lt)):
            out[k_].append(torch.log_softmax(v_.float(), -1))
        prev_tok, prev_ok = h_tok[:, r], h_ok[:, r]
    return {k: torch.stack(v, 1) for k, v in out.items()}       # [B, T, (22,) V]


def part_a(rt, eng, fe, max_plays: int | None = None) -> dict:
    import torch
    from sim._vendor import data as DA
    from sim._vendor import vocab as V
    ds = rt.ds["val"]
    Ts = np.asarray(ds.T)
    idx_all = np.arange(len(ds)) if max_plays is None else np.arange(min(max_plays, len(ds)))
    acc = {k: [0.0, 0] for k in ("kl_player", "kl_ball", "kl_event", "kl_terminal")}
    ce = {f"{w}_{k}": [0.0, 0] for w in ("exact", "fast") for k in ("player", "ball", "event", "terminal")}
    haz = {"exact": [0.0, 0], "fast": [0.0, 0]}
    t0 = time.time()
    pl_slots = None
    for T in sorted(set(Ts[idx_all].tolist())):
        ids = idx_all[Ts[idx_all] == T]
        for c0 in range(0, len(ids), 128):
            chunk = ids[c0:c0 + 128]
            plays = [ds[int(i)] for i in chunk]
            batch = DA.collate(plays, n_emit=23)
            pls = [rt.play("val", int(i)) for i in chunk]
            hist = {k: torch.as_tensor(np.stack([p[k][:T + (1 if k in ("pos", "phase") else 0)] for p in pls]))
                    for k in ("tokens", "ok", "pos", "event", "phase")}
            with torch.no_grad():
                a = _tf_scores("exact", eng, fe, batch, hist, T)
                b = _tf_scores("fast", eng, fe, batch, hist, T)
            if pl_slots is None:
                pl_slots = list(rt.model.slot["offence"]) + list(rt.model.slot["defence"])
            dev = eng.dev
            tok = hist["tokens"].to(dev).long()
            ok = hist["ok"].to(dev).bool()
            ev = hist["event"].to(dev).long()
            term_t = torch.zeros(len(chunk), T, dtype=torch.long, device=dev)
            term_t[:, -1] = torch.as_tensor([p["term"] for p in pls], device=dev)
            tgt = {"player": (tok[:, :, pl_slots], ok[:, :, pl_slots]),
                   "ball": (tok[:, :, rt.model.ball_slot], ok[:, :, rt.model.ball_slot]),
                   "event": (ev, torch.ones_like(ev, dtype=torch.bool)),
                   "terminal": (term_t, torch.ones_like(term_t, dtype=torch.bool))}
            for k in ("player", "ball", "event", "terminal"):
                pa, pb = a[k], b[k]
                fin = torch.isfinite(pa) & torch.isfinite(pb)
                kl = (pa.exp() * torch.where(fin, pa - pb, torch.zeros_like(pa))).sum(-1)
                acc[f"kl_{k}"][0] += float(kl.sum())
                acc[f"kl_{k}"][1] += kl.numel()
                t, msk = tgt[k]
                for w, lp in (("exact", pa), ("fast", pb)):
                    nll = -lp.gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    ce[f"{w}_{k}"][0] += float(nll[msk].sum())
                    ce[f"{w}_{k}"][1] += int(msk.sum())
            for w, lp in (("exact", a["terminal"]), ("fast", b["terminal"])):
                h = 1.0 - lp[..., V.CONTINUE].exp()
                haz[w][0] += float(h.sum())
                haz[w][1] += h.numel()
    mean_haz = {w: v[0] / max(v[1], 1) for w, v in haz.items()}
    REF = 0.019011592492461205
    kl = {k: v[0] / max(v[1], 1) for k, v in acc.items()}
    res = {"n_plays": int(len(idx_all)), "wall_s": round(time.time() - t0, 1),
           "kl": kl, "ce": {k: v[0] / max(v[1], 1) for k, v in ce.items()},
           "mean_hazard": mean_haz, "hazard_ref_model_line": REF,
           "exact_vs_ref_rel": abs(mean_haz["exact"] - REF) / REF,
           "fast_vs_exact_rel": abs(mean_haz["fast"] - mean_haz["exact"]) / mean_haz["exact"]}
    res["pass"] = bool(all(v <= 0.005 for v in kl.values()) and res["fast_vs_exact_rel"] <= 0.005
                       and (max_plays is not None or res["exact_vs_ref_rel"] < 2e-3))
    return res


# ============================================================================ B: rollout distributions
def _summ(out, ST) -> dict:
    T = np.minimum(out["T_hat"], out["event"].shape[1])
    pf = out["pos"][:, list(ST.FRAMES)]
    return ST.rollout_summary(T, out["term"], out["event"], pf)


def _roll(kind, rt, eng, fe, i: int, n: int, B: int, seed: int, temperature: float = 1.0) -> dict:
    """n rollouts of play i -> concatenated numpy outputs (only what the summary needs)."""
    from fastgen import engine as EN
    from fastgen import fast as FA
    from fastgen import parity as PY
    keep = ("T_hat", "term", "event", "pos")
    parts = {k: [] for k in keep}
    for c in range(0, n, B):
        b = min(B, n - c)
        batch, hist, comp = PY.query(rt, [i], b)
        if kind == "exact":
            out = EN.generate(eng, batch, h_cap=rt.h_cap, seed=seed * 1_000 + c, sync_every=8,
                              temperature=temperature)
        else:
            import torch
            sid = torch.arange(c, c + b, device=eng.dev)
            out = FA.generate(fe, batch, h_cap=rt.h_cap, seed=seed, sample_id=sid, temperature=temperature)
        for k in keep:
            parts[k].append(out[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def part_b(rt, eng, fe, ids: list[int], n: int = 1000, seeds=(101, 202, 303)) -> list[dict]:
    from fastgen import stats as ST
    res = []
    for i in ids:
        A = _summ(_roll("exact", rt, eng, fe, i, n, 250, seeds[0]), ST)
        Bs = _summ(_roll("exact", rt, eng, fe, i, n, 250, seeds[1]), ST)
        C = _summ(_roll("fast", rt, eng, fe, i, n, 500, seeds[2]), ST)
        res.append({"i": int(i), "AB": ST.compare(A, Bs), "AC": ST.compare(A, C), "BC": ST.compare(Bs, C),
                    "T_mean": {"A": float(np.mean(A["T"])), "B": float(np.mean(Bs["T"])), "C": float(np.mean(C["T"]))}})
    return res


# ============================================================================ C: forcing / determinism
def part_c(rt, eng, fe, gen=None, max_b: int = 512) -> dict:
    """gen: optional generator `gen(batch, **kw) -> numpy dict` (the stage-3 graph engine)."""
    import torch
    from fastgen import fast as FA
    from fastgen import parity as PY
    from sim import forcing as FO
    from sim import legality as LG
    from sim import paths as PA
    from sim._vendor import vocab as V
    H = rt.h_cap
    g = gen or (lambda batch, **kw: FA.generate(fe, batch, h_cap=H, **kw))  # noqa: E731
    rep = {}
    # true route
    p3 = rt.ds["val"][3]
    s = PY._clean_slot(p3, 25)
    spec = FO.ForceSpec([FO.AgentForce(s, 0, p3.pos[1:26, s].astype(np.float64))]).to_dict()
    batch, hist, comp = PY.query(rt, [3], 16, spec)
    o = g(batch, seed=0, force=comp)
    n = int(min(25, o["T_hat"].min()))
    rep["route_true"] = {"rows_checked_min": n,
                         "max_pos_err": float(np.abs(o["pos"][:, 1:n + 1, s] - p3.pos[1:n + 1, s]).max()),
                         "tokens_equal": bool((o["tokens"][:, :n, s] == p3.tokens[:n, s]).all())}
    rep["route_true"]["ok"] = rep["route_true"]["max_pos_err"] < 1e-4 and rep["route_true"]["tokens_equal"] and n == 25
    # forced catch on a run play
    CAUGHT, FWD, SHOVEL = (V.EVENT_CODE[k] for k in ("pass_outcome_caught", "pass_forward", "pass_shovel"))
    run = PY._run_play(rt)
    batch, hist, comp = PY.query(rt, [run], 12, {"events": {"30": CAUGHT}})
    o = g(batch, seed=1, force=comp)
    ev, ph = o["event"], o["phase"]
    rep["event_catch"] = {"play": run, "event_at_30": bool((ev[:, 30] == CAUGHT).all()),
                          "threw_before": bool(np.isin(ev[:, :30], [FWD, SHOVEL]).any(1).all()),
                          "phase_legal": bool(LG.FORCE_EV[ph[:, 30], CAUGHT].all()),
                          "post_catch_after": bool((ph[:, 31] == V.PHASE_CODE["POST_CATCH"]).all()),
                          "T_gt_30": bool((o["T_hat"] > 30).all())}
    rep["event_catch"]["ok"] = all(v for k, v in rep["event_catch"].items() if k != "play")
    # forced ending
    batch, hist, comp = PY.query(rt, [5], 6, {"terminal": [30, V.TERM_CODE["END_TACKLE"]]})
    o = g(batch, seed=2, force=comp)
    rep["terminal"] = {"ok": bool((o["T_hat"] == 30).all() and (o["term"] == V.TERM_CODE["END_TACKLE"]).all())}
    # leakage: two route edits from row 20 + unforced, same seed / batch
    r0 = 20
    here = p3.pos[r0, 3].astype(np.float64)
    vel = (p3.pos[r0, 3] - p3.pos[r0 - 1, 3]) / PA.DT
    outs = []
    for dy in (None, 15.0, -15.0):
        spec = None if dy is None else FO.ForceSpec([FO.AgentForce(3, r0, PA.route_targets(
            [here, here + np.array([8.0, dy])], here, vel, 7.0, H - r0)["xy"])]).to_dict()
        batch, hist, comp = PY.query(rt, [3], 8, spec)
        outs.append(g(batch, seed=3, force=comp))
    u, a, b = outs
    long_ = (u["T_hat"] > r0 + 3) & (a["T_hat"] > r0 + 3) & (b["T_hat"] > r0 + 3)
    rep["leakage"] = {"same_before": bool(np.array_equal(a["pos"][:, :r0 + 1], b["pos"][:, :r0 + 1])
                                          and np.array_equal(a["pos"][:, :r0 + 1], u["pos"][:, :r0 + 1])
                                          and np.array_equal(a["event"][:, :r0], u["event"][:, :r0])
                                          and np.array_equal(a["tokens"][:, :r0], b["tokens"][:, :r0])),
                      "differs_after": bool(long_.any() and not np.array_equal(a["pos"][long_, r0 + 1:r0 + 3, 3],
                                                                               b["pos"][long_, r0 + 1:r0 + 3, 3]))}
    rep["leakage"]["ok"] = rep["leakage"]["same_before"] and rep["leakage"]["differs_after"]
    # branch: replay each sample's own first R rows (per-sample history), same seed / sample ids / B
    R = 15
    batch, _, _ = PY.query(rt, [3], 8)
    par = g(batch, seed=4)
    keep = par["T_hat"] > R
    # samples that ended before R carry -1 past their end; sanitised (they are not compared)
    hist = {"tokens": torch.as_tensor(np.maximum(par["tokens"][:, :R], 0)), "ok": torch.as_tensor(par["ok"][:, :R]),
            "pos": torch.as_tensor(par["pos"][:, :R + 1]), "event": torch.as_tensor(np.maximum(par["event"][:, :R], 0)),
            "phase": torch.as_tensor(par["phase"][:, :R + 1])}
    ch = g(batch, seed=4, hist=hist)
    rep["branch"] = {"n_long": int(keep.sum()), "shared": ch.get("shared"),
                     "identical": bool(all(np.array_equal(par[k][keep], ch[k][keep], equal_nan=par[k].dtype.kind == "f")
                                           for k in ("pos", "tokens", "event", "phase", "T_hat", "term")))}
    rep["branch"]["ok"] = rep["branch"]["identical"] and rep["branch"]["n_long"] > 0
    # determinism
    o1, o2 = g(batch, seed=5), g(batch, seed=5)
    rep["determinism"] = {"ok": bool(all(np.array_equal(o1[k], o2[k], equal_nan=o1[k].dtype.kind == "f")
                                         for k in ("pos", "tokens", "event", "T_hat", "term", "term_prob")))}
    # FINDING: batch dependence -- sample ids 0..7 alone vs the first 8 of a 64-batch vs of a 512-batch
    fut = {}
    for Bq in (8, 64, min(512, max_b)):
        bq, _, _ = PY.query(rt, [3], Bq)
        o = g(bq, seed=6)
        fut[Bq] = {k: o[k][:8] for k in ("pos", "tokens", "T_hat", "term")}
    same = lambda x, y: [bool(np.array_equal(x["tokens"][j], y["tokens"][j]) and x["T_hat"][j] == y["T_hat"][j])  # noqa: E731
                         for j in range(8)]
    big = min(512, max_b)
    rep["finding_batch_dependence"] = {"same_future_8_vs_64": same(fut[8], fut[64]),
                                       f"same_future_8_vs_{big}": same(fut[8], fut[big])}
    rep["all_ok"] = all(v.get("ok", True) for k, v in rep.items() if isinstance(v, dict) and "ok" in v)
    return rep


# ============================================================================ D: speed, RNG
def part_d(rt, eng, fe, play: int = 49) -> dict:
    import torch
    from fastgen import engine as EN
    from fastgen import fast as FA
    from fastgen import parity as PY
    res = []
    FA.generate(fe, PY.query(rt, [play], 8)[0], h_cap=10, seed=0)
    for B in (1, 64, 256, 500):
        torch.cuda.empty_cache()
        batch = PY.query(rt, [play], B)[0]
        for seed in (11, 12):
            rec = {"B": B, "seed": seed}
            if B <= 256:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = EN.generate(eng, batch, h_cap=rt.h_cap, seed=seed, sync_every=8, to_numpy=False)
                torch.cuda.synchronize()
                rec["exact_s"] = round(time.perf_counter() - t0, 3)
                rec["exact_rows"] = int(min(rt.h_cap, int(o["T_hat"].max())))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = FA.generate(fe, batch, h_cap=rt.h_cap, seed=seed, to_numpy=False)
            torch.cuda.synchronize()
            rec["fast_s"] = round(time.perf_counter() - t0, 3)
            rec["fast_rows"] = int(min(rt.h_cap, int(o["T_hat"].max())))
            rec["fast_ms_per_row"] = round(1e3 * rec["fast_s"] / rec["fast_rows"], 2)
            if "exact_s" in rec:
                rec["exact_ms_per_row"] = round(1e3 * rec["exact_s"] / rec["exact_rows"], 2)
            rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            res.append(rec)
    # 1,000 futures of one play = 2 x 500
    walls = []
    for seed in (21, 22):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for c in (0, 500):
            batch = PY.query(rt, [play], 500)[0]
            FA.generate(fe, batch, h_cap=rt.h_cap, seed=seed, to_numpy=False,
                        sample_id=torch.arange(c, c + 500, device=eng.dev))
        torch.cuda.synchronize()
        walls.append(round(time.perf_counter() - t0, 3))
    return {"runs": res, "fast_1000_wall_s": walls}


def check_rng(dev) -> dict:
    import torch
    from fastgen import sampling as SA
    sid = np.arange(4096)
    ok = True
    for seed, row in ((0, 0), (12345, 77), (2 ** 40 + 3, 239)):
        a = SA.uniforms_np(seed, sid, row, np.arange(25))
        b = SA.uniforms(seed, torch.as_tensor(sid, device=dev), row, torch.arange(25, device=dev)).cpu().numpy()
        ok &= bool(np.array_equal(a, b))
    return {"torch_equals_numpy": ok}


# ============================================================================ entry points (Modal)
def run_a(model_dir: Path, data_dir: Path) -> dict:
    rt, env, eng, fe = _load(model_dir, data_dir)
    return {"env": env, "rng": check_rng(eng.dev), "A": part_a(rt, eng, fe)}


def run_b(model_dir: Path, data_dir: Path, ids: list[int]) -> dict:
    rt, env, eng, fe = _load(model_dir, data_dir)
    return {"env": env, "B": part_b(rt, eng, fe, ids)}


def run_cd(model_dir: Path, data_dir: Path) -> dict:
    rt, env, eng, fe = _load(model_dir, data_dir)
    return {"env": env, "C": part_c(rt, eng, fe), "D": part_d(rt, eng, fe)}


def run_smoke(model_dir: Path, data_dir: Path) -> dict:
    """Tiny shapes through every path, before the real run."""
    rt, env, eng, fe = _load(model_dir, data_dir)
    out = {"env": env, "rng": check_rng(eng.dev), "A": part_a(rt, eng, fe, max_plays=40)}
    out["B"] = part_b(rt, eng, fe, [play_ids()[0]], n=64)
    out["C"] = part_c(rt, eng, fe)
    return out


# ============================================================================ B2: the length diagnostic
def part_b2(rt, eng, fe, fe32, ids: list[int], n: int = 1000) -> list[dict]:
    """Five arms per play, summaries returned (compared locally): A / B exact fp32 at two seed sets
    (floor 1), C / D fast bf16 at two seed sets (floor 2), F fast engine in fp32 (numerics vs
    structure / RNG)."""
    from fastgen import stats as ST
    res = []
    for i in ids:
        arms = {"A": _summ(_roll("exact", rt, eng, fe, i, n, 250, 1101), ST),
                "B": _summ(_roll("exact", rt, eng, fe, i, n, 250, 2202), ST),
                "C": _summ(_roll("fast", rt, eng, fe, i, n, 500, 3303), ST),
                "D": _summ(_roll("fast", rt, eng, fe, i, n, 500, 4404), ST),
                "F": _summ(_roll("fast", rt, eng, fe32, i, n, 250, 5505), ST)}   # fp32 KV: 250 fits
        res.append({"i": int(i), "arms": arms})
    return res


def run_b2(model_dir: Path, data_dir: Path, ids: list[int]) -> dict:
    import torch
    from fastgen import fast as FA
    rt, env, eng, fe = _load(model_dir, data_dir)
    fe32 = FA.FastEngine(rt.model, rt.cb, dtype=torch.float32)
    return {"env": env, "B2": part_b2(rt, eng, fe, fe32, ids)}


# ============================================================================ REF: the gate-v2 reference
# Seed bases. Every arm draws a DIFFERENT seed per play (base * 100_003 + play index) -- stage 2b's arms
# reused one seed for all plays, which makes plays dependent and voids a test over plays (stats.gate_v2).
REF_ARMS = {"R1": ("exact", 1.0, 7001), "R2": ("exact", 1.0, 7002),     # the reference pair
            "R3": ("exact", 1.0, 7003),                                 # calibration: must PASS
            "T102": ("fast", 1.02, 7004), "T105": ("fast", 1.05, 7005)}  # power: temperature 1.02 / 1.05


def part_ref(rt, eng, fe, ids: list[int], n: int = 1000, arms: dict | None = None) -> list[dict]:
    from fastgen import stats as ST
    res = []
    for i in ids:
        row = {"i": int(i)}
        for name, (kind, temp, base) in (arms or REF_ARMS).items():
            B = 250 if kind == "exact" else 500
            row[name] = _summ(_roll(kind, rt, eng, fe, i, n, B, base * 100_003 + int(i), temperature=temp), ST)
        res.append(row)
    return res


def run_ref(model_dir: Path, data_dir: Path, ids: list[int], n: int = 1000) -> dict:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False          # the reference is pure fp32
    torch.backends.cudnn.allow_tf32 = False
    rt, env, eng, fe = _load(model_dir, data_dir)
    env["allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    return {"env": env, "plays": part_ref(rt, eng, fe, ids, n=n)}
