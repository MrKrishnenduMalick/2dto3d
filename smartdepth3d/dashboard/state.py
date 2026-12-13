"""
DashboardState - the parameter-state manager behind the Live Mathematical Graph Dashboard.

Responsibilities
  * remember current / previous / pinned configurations and their rendered views (for before/after comparison)
  * classify every change (reactive.classify_change) -> redraw ONLY affected graphs, re-run the pipeline ONLY if an
    image-affecting parameter (or the frame) changed; the depth network is never re-run (AppState depth cache)
  * cache rendered graphs keyed by the values of the parameters each graph depends on (+ frame), so sliding back to an
    earlier value is instant
The same SmartDepthPipeline / SmartDepthConfig as every other part of the application is used - no second engine.
"""
import json
import time
from typing import Dict, List, Optional

import numpy as np

from ..app_state import AppState
from ..config import SmartDepthConfig
from ..core.pipeline import SmartDepthPipeline, StageResult
from ..research import graphs
from ..research.graphs import GraphContext
from ..viz import bgr2rgb
from . import equations, explain, matrices
from . import reactive as R

VIEWS = ["Normal eye (original)", "Left eye", "Right eye", "Anaglyph"]


def snapshot(res: StageResult) -> Dict[str, np.ndarray]:
    return {"Normal eye (original)": bgr2rgb(res.original), "Left eye": bgr2rgb(res.left),
            "Right eye": bgr2rgb(res.right), "Anaglyph": bgr2rgb(res.anaglyph)}


class DashboardState:
    def __init__(self, st: AppState, clip_len: int = 8):
        self.st = st
        self.clip_len = clip_len
        self.use_video = True
        self.cur_cfg: Optional[SmartDepthConfig] = None
        self.cur_result: Optional[StageResult] = None
        self.cur_key = None
        self.prev_cfg: Optional[SmartDepthConfig] = None
        self.prev_result: Optional[StageResult] = None
        self.pinned: Optional[Dict] = None            # {"cfg":..., "images":...}
        self.last_changes: List = []
        self._cache: Dict = {}
        self._clip_raw: Dict = {}
        self.stats = {"pipeline_runs": 0, "graph_renders": 0, "graph_cache_hits": 0, "network_calls_before": 0}

    # ------------------------------------------------------------------ helpers
    @property
    def is_video(self) -> bool:
        m = self.st.media
        return bool(m and m.kind == "video" and self.use_video)

    def reset(self):
        self.cur_cfg = self.cur_result = self.cur_key = self.prev_cfg = self.prev_result = None
        self.last_changes = []
        self._cache.clear()
        self._clip_raw.clear()

    def _run(self, frame, cfg) -> StageResult:
        self.stats["pipeline_runs"] += 1
        return SmartDepthPipeline(cfg, self.st.ensure_estimator()).run(frame, raw_depth=self.st.raw_depth(frame))

    def frame_label(self, idx) -> str:
        m = self.st.media
        return f"{m.name} frame {m.frame_ids[min(int(idx), len(m.frame_ids) - 1)]}"

    def _clip_signals(self, cfg, idx):
        m = self.st.media
        start = m.frame_ids[min(int(idx), len(m.frame_ids) - 1)]
        key = (m.path, start, self.clip_len)
        if key not in self._clip_raw:
            frames = self.st.load_clip(start, self.clip_len)
            self._clip_raw[key] = [self.st.raw_depth(f) for f in frames]
        raws = self._clip_raw[key]
        return graphs.temporal_signals(cfg, raws) if len(raws) > 1 else None

    # ------------------------------------------------------------------ main entry
    def update(self, cfg: SmartDepthConfig, idx: int, force: bool = False) -> Dict:
        st = self.st
        if st.media is None:
            raise RuntimeError("Load media first")
        frame = st.media.frames[max(0, min(int(idx), len(st.media.frames) - 1))]
        key = (st.media.path, int(idx), st.estimator.model_type if st.estimator else None)
        first = self.cur_cfg is None
        frame_changed = key != self.cur_key
        cs = R.ChangeSet() if first else R.classify_change(self.cur_cfg, cfg, True, self.is_video)
        # A frame change invalidates the previous comparison image even when no
        # configuration changed. Recompute the previous configuration on the
        # newly selected source frame below; never compare two different frames.
        if frame_changed and self.prev_cfg is not None:
            self.prev_result = None
        need_run = first or frame_changed or bool(cs.image) or force
        if cs and not first:
            self.prev_cfg = self.cur_cfg
            self.last_changes = cs.changed
            self.prev_result = self.cur_result if (not frame_changed and self.cur_result is not None) else None
        if need_run:
            if self.prev_cfg is not None and self.prev_result is None:
                self.prev_result = self._run(frame, self.prev_cfg)
            self.cur_result = self._run(frame, cfg)
            st.last_result = self.cur_result
        self.cur_cfg, self.cur_key = cfg.clone(), key
        if force or first or frame_changed:
            redraw = list(R.GRAPH_IDS)
        else:
            redraw = list(cs.graphs)
        return {"result": self.cur_result, "changes": cs, "redraw": redraw, "ran_pipeline": need_run,
                "matrix": force or first or frame_changed or cs.matrix or cs.image, "frame_changed": frame_changed}

    # ------------------------------------------------------------------ graphs
    def render_graph(self, gid: str, cfg: SmartDepthConfig, idx: int):
        """-> (image array, short equation md, detail equation md, was_cached)"""
        res = self.cur_result
        kind = R.data_kind(gid, res is not None, self.is_video)
        deps = R.graph_deps(gid, kind)
        dep_vals = json.dumps({p: cfg.get(p) for p in sorted(deps)}, sort_keys=True, default=str)
        prev_vals = None
        if self.prev_cfg is not None:
            pv = {p: self.prev_cfg.get(p) for p in sorted(deps)}
            prev_vals = json.dumps(pv, sort_keys=True, default=str) if pv != {p: cfg.get(p) for p in sorted(deps)} else None
        data_key = (self.cur_key if kind in ("frame", "video") else None, self.clip_len if kind == "video" else None,
                    self.prev_result is not None and kind == "frame")
        ck = (gid, kind, dep_vals, prev_vals, data_key)
        if ck in self._cache:
            self.stats["graph_cache_hits"] += 1
            return (*self._cache[ck], True)
        signals = self._clip_signals(cfg, idx) if (gid == "temporal" and kind == "video") else None
        ctx = GraphContext(prev_cfg=self.prev_cfg, result=res, prev_result=self.prev_result,
                           frame_width=res.depth_final.shape[1] if res is not None else None, signals=signals,
                           frame_label=self.frame_label(idx) if res is not None else "")
        if kind == "none":
            arr = self._notice("Load an image or video to draw this graph from processed data.")
            out = (arr, equations.data_source_md(gid, "none", ctx), "")
        else:
            fig = graphs.make_graph(gid, cfg, res, None, ctx)
            arr = graphs.fig_to_array(fig)
            short, det = equations.equation_parts(gid, cfg, ctx, kind)
            out = (arr, short, det)
        self.stats["graph_renders"] += 1
        if len(self._cache) > 400:
            self._cache.pop(next(iter(self._cache)))
        self._cache[ck] = out
        return (*out, False)

    @staticmethod
    def _notice(text):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        fig.patch.set_facecolor(graphs.BG)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", color="#94a3b8", wrap=True)
        return graphs.fig_to_array(fig)

    def equation_short(self, gid: Optional[str], cfg: SmartDepthConfig) -> str:
        """Current-equation markdown for a graph id (no drawing). gid None -> anaglyph matrix equation."""
        if gid is None:
            a = cfg.anaglyph
            return (f"$$\\mathbf{{C}}_{{out}}=\\operatorname{{clip}}(\\mathbf{{M}}_L\\mathbf{{C}}_L+\\mathbf{{M}}_R\\mathbf{{C}}_R)\\cdot{a.brightness_boost:g}$$"
                    f"\n\nmethod `{a.method}`, saturation {a.saturation_boost:g} (matrix coefficients are fixed constants)")
        ctx = GraphContext(prev_cfg=self.prev_cfg, result=self.cur_result, prev_result=self.prev_result,
                           frame_width=self.cur_result.depth_final.shape[1] if self.cur_result is not None else None)
        return equations.equation_parts(gid, cfg, ctx, "analytical" if "analytical" in R.DEPS[gid] else None)[0]

    # ------------------------------------------------------------------ matrix panel
    def matrix(self, cfg: SmartDepthConfig, px_pct: float, py_pct: float):
        r = self.cur_result
        h, w = r.anaglyph.shape[:2]
        x, y = int(np.clip(px_pct / 100 * (w - 1), 0, w - 1)), int(np.clip(py_pct / 100 * (h - 1), 0, h - 1))
        calc = matrices.pixel_calc(cfg, r.left, r.right, r.anaglyph, x, y)
        return graphs.fig_to_array(matrices.fig_matrix(calc)), matrices.matrix_md(calc), calc

    # ------------------------------------------------------------------ comparison
    def pin(self):
        if self.cur_result is None:
            return False
        self.pinned = {"cfg": self.cur_cfg.clone(), "images": snapshot(self.cur_result),
                       "result": self.cur_result, "frame_key": self.cur_key}
        return True

    def compare(self, view: str, mode: str):
        """-> (before, after, caption). Never fabricates: returns None before-image when no baseline exists."""
        if self.cur_result is None:
            return None, None, "no frame processed yet"
        after = snapshot(self.cur_result)[view]
        if mode.startswith("Pinned"):
            if self.pinned is None:
                return None, after, "No pinned baseline yet - press 'Pin current as baseline'."
            if self.pinned.get("frame_key") != self.cur_key:
                # Keep the baseline configuration, but evaluate it on the exact
                # current frame so ImageSlider compares aligned source content.
                frame = self.st.media.frames[max(0, min(int(self.cur_key[1]), len(self.st.media.frames) - 1))]
                pinned_result = self._run(frame, self.pinned["cfg"])
                self.pinned["result"] = pinned_result
                self.pinned["images"] = snapshot(pinned_result)
                self.pinned["frame_key"] = self.cur_key
            return self.pinned["images"][view], after, f"BEFORE = pinned settings on selected frame ({self.pinned['cfg'].fingerprint()})  |  AFTER = current ({self.cur_cfg.fingerprint()})"
        if self.prev_result is None:
            return None, after, "No previous configuration yet - change a parameter."
        ch = ", ".join(f"{p.split('.')[-1]} {a} -> {b}" for p, a, b in self.last_changes[:4])
        return snapshot(self.prev_result)[view], after, f"BEFORE = previous ({self.prev_cfg.fingerprint()})  |  AFTER = current ({self.cur_cfg.fingerprint()})  |  {ch}"

    def pinned_changes(self):
        return R.diff_configs(self.pinned["cfg"], self.cur_cfg) if self.pinned else []

    def explain(self) -> str:
        if self.prev_result is None or not self.last_changes:
            return "_Change a parameter to see its explanation._"
        return explain.explain_change(self.last_changes, self.prev_result, self.cur_result)

    def change_summary(self, out: Dict) -> str:
        cs = out["changes"]
        if cs:
            ch = ", ".join(f"`{p}` {a} -> {b}" for p, a, b in cs.changed[:6]) + (" ..." if len(cs.changed) > 6 else "")
            gs = ", ".join(R.TITLES[g].split()[0] for g in out["redraw"]) or "none"
        else:
            last = ", ".join(f"`{p}` {a} -> {b}" for p, a, b in self.last_changes[:4])
            ch = "none (frame change / initial draw)" if out["frame_changed"] else ("nothing new" + (f"; last change: {last}" if last else ""))
            gs = "all" if len(out["redraw"]) == 9 else (", ".join(R.TITLES[g].split()[0] for g in out["redraw"]) or "none")
        return (f"**Config `{self.cur_cfg.fingerprint()}`**  |  changed: {ch}  |  graphs redrawn: **{gs}**  |  "
                f"pipeline re-run: **{'yes' if out['ran_pipeline'] else 'no'}**  |  depth network re-run: **no** (cached; model change only)  |  "
                f"cache: {self.stats['graph_cache_hits']} hits / {self.stats['graph_renders']} renders")
