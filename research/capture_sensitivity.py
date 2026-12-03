"""Capture first-answer-token Fisher gradients on author calibration prompts."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from qwen_vl_layout import projection_shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root / "author/masquant")]
    from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

    capture = json.loads((args.traces / "capture.json").read_text())
    names = projection_shapes(capture["model_config"])
    model_path = Path(capture["model"])
    if any(i < 0 or i >= capture["samples"] for i in args.indices):
        parser.error("Index exceeds recorded calibration prompts")
    args.output.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    attention = "flash_attention_2" if args.device == "cuda" else "sdpa"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=dtype, device_map={"": 0 if args.device == "cuda" else "cpu"},
        attn_implementation=attention,
    ).to(args.device).eval()
    model.requires_grad_(False)
    modules = dict(model.named_modules())
    if args.device == "cpu":
        for name in names:
            module = modules[name]
            assert isinstance(module, torch.nn.Linear)
            linear = module.forward

            def dense_forward(value, multi_modal_mask=None, *, linear=linear):
                # The author's SDPA path forwards its optional grouping mask to these dense projections.
                return linear(value)

            module.forward = dense_forward
    selected = torch.empty(0, dtype=torch.int64)
    gradients = {}
    handles = []

    def require_grad(module, inputs, output):
        return output.detach().requires_grad_(True)

    handles.append(model.get_input_embeddings().register_forward_hook(require_grad))

    def observe(name):
        def register(module, inputs, output):
            def save(grad):
                gradients[name] = grad[0].index_select(0, selected).float().cpu()
            output.register_hook(save)
        return register

    handles.extend(modules[name].register_forward_hook(observe(name)) for name in names)
    source = torch.load(capture["cache"], map_location="cpu", weights_only=False, mmap=True)
    try:
        for idx in sorted(set(args.indices)):
            dest = args.output / f"grad-{idx:03}.pt"
            if dest.exists():
                continue
            start = time.perf_counter()
            prefix = torch.load(args.traces / f"sample-{idx:03}.pt", map_location="cpu", weights_only=True, mmap=True)
            selected = torch.cat((prefix["image_positions"], prefix["text_positions"])).to(args.device)
            entries = {k: v.to(args.device) for k, v in source[idx].items() if torch.is_tensor(v)}
            gradients.clear()
            value = model.model(**entries, use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            log_probs = F.log_softmax(model.lm_head(value).float().flatten(), dim=0)
            p = log_probs.detach().exp().cpu()
            labels = torch.multinomial(p, 4, replacement=True, generator=torch.Generator().manual_seed(2+idx))
            # Four independent teacher-token draws yield a single VJP with the Fisher covariance.
            target = -log_probs[labels.to(args.device)].sum() / math.sqrt(len(labels))
            target.backward()
            if set(gradients) != set(names):
                raise RuntimeError(f"Incomplete gradient trace at sample {idx}: {len(gradients)}")
            for name, values in gradients.items():
                if values.shape != (len(selected), names[name][0]) or not torch.isfinite(values).all():
                    raise RuntimeError(f"Bad gradient {name}: {values.shape}")
            data = {"index": idx, "device": args.device, "dtype": str(dtype), "attention": attention,
                    "labels": labels, "image_positions": prefix["image_positions"],
                    "text_positions": prefix["text_positions"], "gradients": gradients,
                    "max_teacher_prob": float(p.max()), "seconds": time.perf_counter()-start,
                    "objective": "Sampled first-answer-token Fisher VJP; no dataset answer labels."}
            tmp = dest.with_suffix(".partial")
            torch.save(data, tmp)
            tmp.replace(dest)
            print("gradient trace", idx, len(gradients), data["seconds"], flush=True)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()

