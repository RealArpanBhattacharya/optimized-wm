"""MODEL + DATA RUNTIME FOR THE SIMULATOR (torch; runs inside the Modal container).

Loads ONE model (config + weights) and the val split from the read-only Volume, and turns a request
(play index, history, ForceSpec, seed) into a rollout. Everything the local server sends or receives
is plain JSON-able data; the tensors live here.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from . import forcing as FO
from . import generate as GE
from ._vendor import codebook as CB
from ._vendor import data as DA
from ._vendor import vocab as V

VENDOR = Path(__file__).resolve().parent / "_vendor"
SPLITS = ("val", "val_iid")          # NEVER test


def build_model(cfg: dict):
    """`train.build_model` of the vendored commit, with the multi-horizon codebook path pointed at
    the vendored copy (the model reads it by path at construction; the head sizes depend on it)."""
    from ._vendor import model as MO
    m = copy.deepcopy(cfg["model"])
    if m.get("mh"):
        m["mh"]["codebook"] = str(VENDOR / Path(m["mh"]["codebook"]).name)
    return MO.WorldModel(MO.Config(
        vocab=m["vocab"], d_model=m["d_model"], n_head=m["n_head"], d_ff=m["d_ff"],
        n_block=m["n_block"], dropout=m.get("dropout", 0.0),
        resid_dropout=m.get("resid_dropout", 0.0),
        rope_base=m.get("rope_base", 500.0), with_ball=m["with_ball"],
        ordering=m["ordering"], use_context=m.get("use_context", True),
        pos_hidden=m.get("pos_hidden", 320),
        tie_pattern=m.get("pattern", "alternate_time_first"),
        semantic=m.get("semantic"), mh=m.get("mh"),
        interaction=m.get("interaction", "full"), time_window=m.get("time_window"),
        player_roles=m.get("player_roles", True),
        prev_token_input=m.get("prev_token_input", True),
        prefix_len=m.get("prefix_len", 0), ball_decode_bound=m.get("ball_decode_bound"),
        relation_inputs=m.get("relation_inputs", False),
        geometry_inputs=m.get("geometry_inputs", False), pair_bias=m.get("pair_bias", False),
        aux_labels=m.get("aux_labels", False)))


class Runtime:
    def __init__(self, model_dir: Path, data_dir: Path, device: str = "cuda"):
        import torch
        t0 = time.time()
        self.model_dir, self.data_dir = Path(model_dir), Path(data_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text())
        summ = json.loads((self.data_dir / "summary.json").read_text())
        self.cb = CB.load(self.data_dir / "codebook_V1024.npz", expect_hash=summ["codebook"]["hash"])
        self.dev = torch.device(device)
        model = build_model(self.cfg).to(self.dev)
        st = torch.load(self.model_dir / "best.ckpt", map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(st["model"] if "model" in st else st, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"state_dict mismatch: missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}")
        if st.get("codebook_hash") not in (None, self.cb.hash):
            raise RuntimeError(f"checkpoint codebook {st.get('codebook_hash')} != data {self.cb.hash}")
        model.eval()
        self.model = model
        self.ckpt_meta = {k: st[k] for k in ("update", "global_step", "monitor_metric") if k in st}
        self.ds = {s: DA.PlayDataset(self.data_dir, s, with_ball=True) for s in SPLITS
                   if (self.data_dir / s).is_dir()}
        from ._vendor.rollout import h_cap_for
        self.h_cap = h_cap_for()
        self.load_s = round(time.time() - t0, 2)

    # ------------------------------------------------------------------ plays
    def index(self, split: str) -> list[dict]:
        """One row per play: what the play picker needs (no positions)."""
        ds = self.ds[split]
        out = []
        for i in range(len(ds)):
            s, r = ds.index[i]
            a = ds.shards[s]["a"]
            o1 = int(a["offsets"][r + 1])
            ctx = np.asarray(a["ctx"][r])
            out.append({"i": i, "game_id": int(a["game_id"][r]), "play_id": int(a["play_id"][r]),
                        "season": int(a["season"][r]), "week": int(a["week"][r]), "T": int(ds.T[i]),
                        "term": int(a["term_code"][o1 - 1]),
                        "down": int(ctx[0]), "togo": float(ctx[1]), "yardline": float(ctx[2])})
        return out

    def play(self, split: str, i: int) -> dict:
        """The real play: snap / prefix / truth arrays + slot labels, for display and for a
        truth-history branch."""
        p = self.ds[split][int(i)]
        ev, ph = V.collapse_mid(p.mid * (np.asarray(p.mid_valid) > 0))
        return {"split": split, "i": int(i), "meta": p.meta, "T": int(p.T),
                "pos": p.pos.astype(np.float32), "tokens": p.tokens.astype(np.int64),
                "ok": p.step_ok, "event": ev, "phase": ph,
                "term": int(p.term[-1]), "role_id": p.role_id.astype(np.int64),
                "side_id": p.side_id.astype(np.int64), "ctx": p.ctx.astype(np.float32),
                "pre_pos": p.pre_pos.astype(np.float32), "_play": p}

    # ------------------------------------------------------------------ rollout
    def rollout(self, split: str, i: int, *, seed: int, spec: dict | None = None,
                hist: dict | None = None, hist_rows: int = 0, temperature: float = 1.0) -> dict:
        """hist = None (from the snap), {"source": "truth"} (the real play's first `hist_rows`
        rows), or explicit arrays {"tokens" [R, E], "ok", "pos" [R+1, E, 2], "event" [R],
        "phase" [R+1]} from a previous rollout."""
        import torch
        pl = self.play(split, i)
        batch = DA.collate([pl["_play"]], n_emit=23)
        R = 0
        h = None
        if hist is not None:
            if hist.get("source") == "truth":
                R = int(hist_rows)
                if not 0 < R <= pl["T"]:
                    raise FO.SpecError(f"truth history of {R} rows on a {pl['T']}-step play")
                src = {"tokens": pl["tokens"][:R], "ok": pl["ok"][:R], "pos": pl["pos"][:R + 1],
                       "event": pl["event"][:R], "phase": pl["phase"][:R + 1]}
            else:
                src = {k: np.asarray(hist[k]) for k in ("tokens", "ok", "pos", "event", "phase")}
                R = int(src["tokens"].shape[0])
            h = {k: torch.as_tensor(np.asarray(v))[None] for k, v in src.items()}
        start_phase = int(h["phase"][0, R]) if h is not None else V.PHASE_START
        fs = FO.ForceSpec.from_dict(spec)
        comp = FO.compile_spec(fs, h_cap=self.h_cap, start_row=R, start_phase=start_phase)
        t0 = time.time()
        out = GE.generate(self.model, batch, self.cb, h_cap=self.h_cap, temperature=temperature,
                          seed=seed, hist=h, force=comp)
        torch.cuda.synchronize() if self.dev.type == "cuda" else None
        wall = time.time() - t0
        T_hat = int(out["T_hat"][0])
        L = T_hat + 1
        fr = out["force_resid"][0]
        return {"T": T_hat, "term": int(out["term"][0]), "nonterm": bool(out["nonterm"][0]),
                "pos": out["pos"][0, :L].tolist(),          # exact float32: a branch replays it
                "tokens": np.maximum(out["tokens"][0, :T_hat], 0).tolist(),
                "ok": out["ok"][0, :T_hat].astype(int).tolist(),
                "event": out["event"][0, :T_hat].tolist(), "phase": out["phase"][0, :L].tolist(),
                "p_end": (1.0 - out["term_prob"][0, :T_hat, V.CONTINUE]).round(4).tolist(),
                "force_resid_max": float(np.nanmax(fr)) if np.isfinite(fr).any() else None,
                "hist_rows": R, "seed": int(seed), "wall_s": round(wall, 3)}
