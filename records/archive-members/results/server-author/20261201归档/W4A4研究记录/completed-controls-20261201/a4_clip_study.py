"""Calibrate activation clipping on the frozen MASQuant path, then compare on held-out questions."""
import json
import os
from pathlib import Path
import runpy
import sys

import torch
import torch.nn.functional as F

ROOT = Path.home() / "masquant-repro"
STUDY = ROOT / "results" / "w4a4-clip-20261201"
sys.path.insert(0, str(ROOT / "author/masquant"))
sys.path.insert(0, str(ROOT))
RATIOS = (1.0, 0.85, 0.65, 0.4, 0.2, 0.08, 0.025)


def bound(x, ratio):
    if ratio == 1.0:
        return x
    limit = x.abs().amax(dim=-1, keepdim=True) * ratio
    return x.clamp(-limit, limit)


def calibrate(model, modules):
    data_path = ROOT / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    samples = torch.load(data_path, map_location="cpu", weights_only=False)
    assert len(samples) == 128
    model.to("cuda").eval()
    grid = torch.tensor(RATIOS, device="cuda", dtype=torch.bfloat16)[:, None, None]
    errors = torch.zeros(len(modules), 2, len(RATIOS), device="cuda", dtype=torch.float64)
    token_rows = {}
    handles = []
    counts = {}
    for idx, (name, module) in enumerate(modules):
        # Fixed output coordinates approximate error after projection by the shared W4 weight.
        generator = torch.Generator().manual_seed(20261201 + idx)
        channels = torch.randperm(module.q_weight.shape[0], generator=generator)[:64]
        weight = module.q_weight[channels].float().contiguous()
        def hook(quant, args, idx=idx, weight=weight):
            phase = counts[idx]
            counts[idx] += 1
            if phase == 0:
                return
            assert phase in (1, 2)
            selected = args[0][0].index_select(0, token_rows[phase])
            limits = selected.abs().amax(-1, keepdim=True) * grid
            candidates = selected.unsqueeze(0).clamp(-limits, limits)
            quantized = quant.forward(candidates)
            reference = F.linear(selected.float(), weight)
            difference = F.linear((quantized.float() - selected.float()), weight)
            loss = difference.square().mean((1, 2)) / reference.square().mean().clamp_min(1e-12)
            errors[idx, phase-1] += loss
        handles.append(module.act_quantizer.register_forward_pre_hook(hook))
    with torch.inference_mode():
        for index, entry in enumerate(samples):
            inputs = {k:v.to("cuda") for k,v in entry.items() if isinstance(v,torch.Tensor)}
            ids = inputs["input_ids"][0]
            image = ids == model.config.image_token_id
            for phase, mask in [(1, image), (2, (~image) & inputs["attention_mask"][0].bool())]:
                positions = mask.nonzero().flatten()
                assert positions.numel() > 0
                take = torch.linspace(0, positions.numel()-1, min(12, positions.numel()), device="cuda").round().long()
                token_rows[phase] = positions[take]
            counts = dict.fromkeys(range(len(modules)), 0)
            model(**inputs, use_cache=False)
            assert set(counts.values()) == {3}
            if index % 8 == 0:
                print(f"calibration {index+1}/128", flush=True)
    for handle in handles:
        handle.remove()
    errors = errors.cpu() / len(samples)
    assert torch.isfinite(errors).all()
    settings = {}
    for idx, (name, _) in enumerate(modules):
        shared = int(errors[idx].mean(dim=0).argmin())
        settings[name] = dict(shared=RATIOS[shared], image=RATIOS[int(errors[idx,0].argmin())],
                              text=RATIOS[int(errors[idx,1].argmin())], errors=errors[idx].tolist())
    target = STUDY / "calibration.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(samples=len(samples), grid=RATIOS, settings=settings)))
    temporary.replace(target)


def install(modules, group):
    settings = json.loads((STUDY / "calibration.json").read_text())["settings"]
    assert set(settings) == {n for n,m in modules}
    for name, module in modules:
        factors = settings[name]
        ratios = [1.0, factors["shared"], factors["shared"]] if group == "shared" else [1.0,factors["image"],factors["text"]]
        phase = [0]
        def start(m, args, phase=phase):
            phase[0] = 0
        def limit(quant, args, phase=phase, ratios=ratios):
            ratio = ratios[phase[0]]
            phase[0] += 1
            if ratio != 1:
                return (bound(args[0], ratio),)
        def finish(m, args, value, phase=phase):
            assert phase[0] == 3
        module.register_forward_pre_hook(start)
        module.act_quantizer.register_forward_pre_hook(limit)
        module.register_forward_hook(finish)


def evaluate(llm, config, logger):
    from quantize.int_linear import QuantLinear
    group = os.environ["CLIP_GROUP"]
    modules = [(n,m) for n,m in llm.model.named_modules() if isinstance(m,QuantLinear)]
    assert len(modules) == 252 and sum(m.Lv is not None for _,m in modules) == 216
    assert all(m.mode == "infer" and m.act_quantizer.n_bits == m.weight_quantizer.n_bits == 4 for _,m in modules)
    if group == "calibrate":
        return calibrate(llm.model, modules)
    assert group in ("native", "shared", "split")
    if group != "native":
        install(modules, group)
    from clip_holdout_eval import evaluate_model
    output = STUDY / group
    output.mkdir()
    return evaluate_model(config.model, llm.model, output, 32)


if __name__ == "__main__":
    import main
    main.evaluate = evaluate
    runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")
