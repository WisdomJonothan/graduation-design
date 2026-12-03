"""Use author SplitQ settings with a shared-GPU memory ceiling."""
import json
import os
from pathlib import Path
import sys
import torch

from splitq.calibrate import main

work = Path(__file__).resolve().parent
project = Path.home() / "masquant-repro"
gpu = torch.cuda.get_device_properties(0)
cap = int(os.environ.get("SPLITQ_ALLOC_MIB", "13500"))
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**20 / gpu.total_memory))
x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
assert (x @ x == 8).all()
print("CUDA preflight:", gpu.name, torch.__version__, torch.version.cuda, "cap MiB", cap, flush=True)
selection = json.loads((work / "selection.json").read_text())
sys.argv = ["splitq.calibrate", "--config", str(work / "SplitQ/configs/qwen2_5_vl.yaml"),
            "--model-path", str(project / "models/Qwen2.5-VL-3B-Instruct"),
            "--data-path", selection["source_path"], "--image-folder", str(work / "images"),
            "--output-dir", str(work / "author-default-w4a4")]
main()
