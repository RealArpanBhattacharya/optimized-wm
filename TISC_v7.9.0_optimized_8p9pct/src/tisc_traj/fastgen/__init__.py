"""FASTGEN: fast batched rollout generation (target: 1,000 futures of one input in <= 0.5 s GPU wall
time). Isolated package: imports nothing it modifies; the model line (`worldmodel/`) and the demo
(`product_demo/`) are read-only references. See README.md and AGENT.md §3 2026-11-18 (fastgen).

Nothing here imports torch at module import, so `modal run src/tisc_traj/fastgen/modal_app.py` works
from the torch-free laptop venv; every torch path runs inside the Modal container.
"""
