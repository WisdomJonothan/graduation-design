import sys
from pathlib import Path

ROOT = Path.home() / "masquant-repro"
sys.path.insert(0, str(ROOT/"author/masquant"))
sys.path.insert(0, str(ROOT))
import torch
from clip_holdout_eval import evaluate_model
from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

model_path = ROOT / "models/Qwen2.5-VL-3B-Instruct"
output = ROOT / "results/w4a4-clip-20261201/bf16"
output.mkdir()
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map={"":0},
    attn_implementation="flash_attention_2", local_files_only=True).eval()
evaluate_model(model_path, model, output, 32)
