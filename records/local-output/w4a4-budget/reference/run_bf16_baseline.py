import json
import os
import runpy
from pathlib import Path

from author_eval import ROOT
from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

source = (ROOT / "continue_fp16.py").read_text()
source = source.replace('import pdb', 'import pdb\nimport os')
source = source.replace('    for number, request in enumerate(requests, 1):', '''    pilot = os.environ.get("BF16_PILOT") == "1"
    if pilot:
        previous = ROOT / "results/author-fp16-continuation-full/failures.jsonl"
        ids = {json.loads(line)["doc_id"] for line in previous.read_text().splitlines()}
        requests = [request for request in requests if request.args[3] in ids]
        assert len(requests) == len(ids) == 11
    for number, request in enumerate(requests, 1):''')
source = source.replace('    return responses', '''    if pilot:
        raise SystemExit(0)
    return responses''')
source = source.replace('output = ROOT / "results" / "author-fp16-continuation-full"', '''label = "bf16-pilot" if os.environ.get("BF16_PILOT") == "1" else "bf16-continuation"
output = ROOT / "results" / f"author-{label}-full"''')
source = source[:source.rindex('evaluate_model(')]
source += '''path = ROOT / "models/Qwen2.5-VL-3B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    path, torch_dtype=torch.bfloat16, device_map={"": 0},
    attn_implementation="flash_attention_2", local_files_only=True,
).eval()
evaluate_model(path, model=model, label=label)
'''
exec(compile(source, str(ROOT / "continue_fp16.py"), "exec"))
