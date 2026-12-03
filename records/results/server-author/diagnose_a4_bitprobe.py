import json
import os
import runpy
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "author/masquant"))
OUT = ROOT / "results/w4a4-causal-probes"
OUT.mkdir(exist_ok=True)
variant = os.environ["DIAG_VARIANT"]


def evaluate(model):
    model = model.to("cuda").eval()
    if variant in ("a4-layer1-oproj-a6", "a4-layer1-oproj-a8"):
        model.model.language_model.layers[1].self_attn.o_proj.act_quantizer.change_n_bits(int(variant.rsplit("a",1)[1]))
    if variant == "a4-layer1-oproj-a16":
        model.model.language_model.layers[1].self_attn.o_proj.act_quantizer.change_n_bits(16)
    elif variant == "a4-layer1-all-a16":
        from quantize.int_linear import QuantLinear
        for m in model.model.language_model.layers[1].modules():
            if isinstance(m, QuantLinear):
                m.act_quantizer.change_n_bits(16)
    from custom_dataset import prepare_dataset
    from quantize.int_linear import QuantLinear
    processor = AutoProcessor.from_pretrained(ROOT / "models/Qwen2.5-VL-3B-Instruct")
    audit = []
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            audit.append({"name": name, "wbits": module.weight_quantizer.n_bits,
                          "abits": module.act_quantizer.n_bits,
                          "cmc": getattr(module, "Lv", None) is not None,
                          "finite_weight": bool(torch.isfinite(module.q_weight).all()),
                          "finite_scale": bool(torch.isfinite(module.text_smooth_scale).all())})
    (OUT / f"{variant}-audit.json").write_text(json.dumps(audit, indent=2))
    for index, messages in enumerate(prepare_dataset(16, "text-vision")):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt", padding=True).to("cuda")
        ids = inputs.input_ids.cpu()
        mask = ids[0] == model.config.image_token_id
        positions = torch.cat([p[torch.linspace(0, len(p)-1, min(32,len(p))).long()]
                               for p in (mask.nonzero().flatten(), (~mask).nonzero().flatten()) if len(p)])
        sampled_mask = mask[positions]
        ref_path = ROOT / "results/w4a4-diagnosis16" / f"reference-{index}.pt"
        refs = {}
        rows = []
        if variant != "bf16":
            refs = torch.load(ref_path, map_location="cpu", weights_only=True)
            assert torch.equal(ids, refs["input_ids"])
        else:
            refs["input_ids"] = ids
        handles = []

        def hook(layer):
            def observe(module, args, result):
                hidden = result[0] if isinstance(result, tuple) else result
                values = hidden.detach()[0, positions.to(hidden.device)].float().cpu()
                if variant == "bf16":
                    refs[str(layer)] = values.to(torch.bfloat16)
                    return
                target = refs[str(layer)].float()
                for modality, selected in (("vision", sampled_mask), ("text", ~sampled_mask)):
                    a, b = values[selected], target[selected]
                    delta = a - b
                    rows.append({"layer": layer, "modality": modality, "tokens": int(selected.sum()),
                                 "finite": bool(torch.isfinite(a).all()),
                                 "mae": float(delta.abs().mean()),
                                 "relative_rmse": float(delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)),
                                 "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())})
            return observe
        for layer, block in enumerate(model.model.language_model.layers):
            handles.append(block.register_forward_hook(hook(layer)))
        linears = {}
        for name, module in model.named_modules():
            parts = name.split(".")
            if "layers" in parts and parts.index("layers") + 1 < len(parts) and parts[parts.index("layers")+1].isdigit():
                layer_id = int(parts[parts.index("layers")+1])
                if layer_id < 4 and (isinstance(module, QuantLinear) or isinstance(module, torch.nn.Linear)):
                    linears[name] = module
                    if variant == "bf16":
                        def capture(m, args, result, key=name):
                            refs["input:"+key] = args[0].detach()[0, positions.to(args[0].device)].cpu()
                        handles.append(module.register_forward_hook(capture))
        with torch.inference_mode():
            output = model(**inputs, use_cache=False)
            next_id = int(output.logits[0, -1].argmax())
        for handle in handles:
            handle.remove()
        local_rows = []
        if False:
            with torch.inference_mode():
                for name, module in linears.items():
                    clean = refs["input:"+name].to("cuda").unsqueeze(0)
                    for modality, selected in (("vision",sampled_mask),("text",~sampled_mask)):
                        x = clean[:, selected.to("cuda")]
                        if x.shape[1] < 2:
                            continue
                        yes = torch.ones_like(x,dtype=torch.bool)
                        no = torch.zeros_like(yes)
                        masks = (no,yes,no) if modality == "vision" else (no,no,yes)
                        target = torch.nn.functional.linear(x,module.weight,module.bias)
                        train = module.forward_mas_train(x,masks)
                        infer = module.forward_mas_infer(x,masks)
                        lv,rv = module.Lv,module.Rv
                        try:
                            module.Lv,module.Rv = None,None
                            no_cmc = module.forward_mas_infer(x,masks)
                        finally:
                            module.Lv,module.Rv = lv,rv
                        def error(a,b):
                            return float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))
                        scale = module.vision_smooth_scale if modality == "vision" else module.text_smooth_scale
                        local_rows.append(dict(name=name,modality=modality,train_vs_float=error(train,target),
                            infer_vs_float=error(infer,target),no_cmc_vs_float=error(no_cmc,target),
                            infer_vs_train=error(infer,train),scale_abs_min=float(scale.abs().min()),
                            scale_nonpositive=int((scale<=0).sum()),finite=bool(torch.isfinite(infer).all())))
        if variant == "bf16":
            torch.save(refs, ref_path)
        report = {"variant": variant, "calibration_index": index, "next_token": next_id,
                  "next_text": processor.tokenizer.decode([next_id]), "layers": rows, "local_replay": local_rows, "selected_positions": positions.tolist()}
        (OUT / f"{variant}-sample-{index}.json").write_text(json.dumps(report, indent=2))
        print(f"{variant} sample {index} complete", flush=True)
        del output, refs, inputs
        torch.cuda.empty_cache()


if variant in ("bf16", "bf16-sdpa"):
    from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        ROOT / "models/Qwen2.5-VL-3B-Instruct", torch_dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation=("sdpa" if variant == "bf16-sdpa" else "flash_attention_2")).eval()
    if variant == "bf16-sdpa":
        import types
        def float_linear(self, x, multi_modal_mask=None):
            return torch.nn.functional.linear(x, self.weight, self.bias)
        for module in model.model.language_model.modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = types.MethodType(float_linear, module)
    evaluate(model)
else:
    import main
    main.evaluate = lambda llm, args, logger: evaluate(llm.model)
    runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")
