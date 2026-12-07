#!/usr/bin/env python3
"""End-to-end through a REAL running Gradio server (pseudo-depth, synthetic video). Run: python tests/e2e_gradio_client.py"""
import inspect, os, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gradio as gr
from gradio_client import Client, handle_file

import app
from smartdepth3d.app_state import AppState
from smartdepth3d.config import load_config
from smartdepth3d.studio.controls import cfg_values

tmp = tempfile.mkdtemp()
vid = os.path.join(tmp, "in.mp4")
w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180))
for i in range(48):
    b = np.full((180, 320, 3), 25 if i < 24 else 230, np.uint8)
    cv2.circle(b, (80 + 3 * i, 90), 35, (255, 255, 255) if i < 24 else (20, 20, 20), -1)
    w.write(b)
w.release()
av = os.path.join(tmp, "av.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", vid, "-f", "lavfi", "-i", "sine=duration=4", "-shortest",
                "-c:v", "copy", "-c:a", "aac", av])

st = AppState(load_config(), 480)
st.cfg.output.output_dir = os.path.join(tmp, "out")
demo = app.build_app(st)
kw = {"css": app.CSS} if "css" in inspect.signature(gr.Blocks.launch).parameters else {}
demo.queue().launch(prevent_thread_lock=True, server_port=7898, quiet=True, **kw)
c = Client("http://127.0.0.1:7898", verbose=False)
ok = lambda m: print("PASS", m)

r = c.predict(handle_file(av), "pseudo", 480, api_name="/do_load")
assert "2 scene" in r[0], r[0]; ok("upload + scene detection: " + r[0].splitlines()[0])
vals = cfg_values(st.cfg)
EX = ["Anaglyph", "Previous change", 50, 50]
c.predict(0, *vals, *EX, api_name="/do_preview"); fp0 = st.cfg.fingerprint()
v2 = list(vals); v2[0] = 60.0
r2 = c.predict(0, *v2, *EX, api_name="/do_preview")
assert st.cfg.disparity.max_disparity == 60 and st.cfg.fingerprint() != fp0; ok("slider -> engine config (fingerprint changed)")
assert "graphs redrawn: **1, 2, 3, 7**" in r2[4].replace("\n", " "), r2[4]
ok("dashboard redrew ONLY graphs 1,2,3,7 for a max_disparity change: " + r2[4][:200])
c.predict("Dramatic", api_name="/apply_preset"); assert st.cfg.disparity.max_disparity == 54; ok("preset applied")
vals = cfg_values(st.cfg)
rep = c.predict("auto-detect", *vals, api_name="/do_autocal")[-1]; assert "recommended" in rep; ok("auto-calibration report")
cv2.imwrite(os.path.join(tmp, "ref.png"), st.last_result.anaglyph)
rr = c.predict(handle_file(os.path.join(tmp, "ref.png")), 0, *cfg_values(st.cfg), api_name="/do_ref")[-1]
assert "approximation" in rr; ok("reference matching (heuristic) report")
rs = c.predict(0, api_name="/run_stages"); assert len(rs[0]) == 13 and rs[3]["config_fingerprint"] == st.cfg.fingerprint()
ok("research stages: 13 images, fingerprint equals Studio's")
for g in ("Depth -> disparity (linear vs non-linear)", "Depth histogram", "Disparity histogram", "Foreground enhancement", "Temporal stabilisation"):
    c.predict(g, api_name="/draw")
ok("research graphs")
c.predict(["raw", "final"], True, 64, 0.35, 35, -60, api_name="/surf"); ok("3D surface")
e = c.predict(["complete_smartdepth3d", "naive_baseline", "no_temporal_stabilization"], 0, 6, api_name="/run_ex")
assert len(e[0]["data"]) == 3; ok("experiments + zip export")
c.predict(*cfg_values(st.cfg), api_name="/sc_save_fn"); assert st.scene_overrides is not None; ok("scene override saved")
g = c.predict(*cfg_values(st.cfg), api_name="/lambda_2"); ok("export global: " + g[0])
s = c.predict(*cfg_values(st.cfg), api_name="/lambda_3"); ok("export per-scene: " + s[0])
print("ALL E2E CHECKS PASSED")
