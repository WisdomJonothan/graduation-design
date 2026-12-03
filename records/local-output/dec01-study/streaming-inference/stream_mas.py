"""Inference-only replacement for the VL decoder conversion in mas_quantize_model."""
from pathlib import Path
import torch


def read_cmc(path):
    result = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=True)
    if set(result) != {"vision"}:
        raise ValueError("Expected a VL visual-only CMC checkpoint")
    return result


@torch.no_grad()
def convert_projection(mod, scales, factors, keep_original_on_cpu=False):
    weight = mod.weight
    if mod.mode != "infer" or weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("Expected a fresh BF16 inference QuantLinear")
    for modality, scale in zip(("text", "vision", "audio"), scales):
        setattr(mod, modality + "_smooth_scale", scale.to(weight.device))
    if factors is not None:
        for src, dst in (("L", "Lv"), ("R", "Rv")):
            assert factors[src].device.type == "cpu"
            setattr(mod, dst, factors[src].to(device=weight.device, dtype=weight.dtype))
    # This is the same weight operation and cast order as the frozen author source.
    quantized = mod.weight_quantizer((weight.to(torch.bfloat16) * mod.text_smooth_scale).to(weight.dtype))
    if quantized.data_ptr() == weight.data_ptr():
        raise RuntimeError("The quantizer returned the original storage")
    mod.register_buffer("q_weight", quantized)
    if keep_original_on_cpu:
        # Deliberately outside registered state. A later model.cuda() cannot move it.
        mod.__dict__["original_weight_cpu"] = weight.detach().to("cpu",copy=True)
    # Preserve shape-free callers which only read weight.device or weight.dtype.
    # An empty independent storage also catches unintended reads of the dense weight.
    mod.weight = weight.new_empty(0)


@torch.no_grad()
def mas_quantize_model(model, low_rank_adapters, text_scales, vision_scales, audio_scales, args):
    from models.int_qwen_vl_layer import QuantQwenDecoderLayerV2
    from quantize.int_linear import QuantLinear
    if args.mode != "infer" or "omni" in args.model.lower() or not args.quantize:
        raise ValueError("This loader only supports VL inference")
    layers = model.model.language_model.layers
    expected = len(layers)*7
    cmc = low_rank_adapters["vision"]
    assert len(cmc) == len(layers)*6 and set(text_scales) == set(vision_scales) == set(audio_scales)
    visited=set()
    for idx in range(len(layers)):
        # Replace the original model reference before converting projections.
        layer = QuantQwenDecoderLayerV2(model.config, layers[idx], args, layer_idx=idx).to("cuda")
        layers[idx] = layer
        layer.set_quant_state(weight_quant=True, act_quant=True)
        for suffix, mod in layer.named_modules():
            if not isinstance(mod, QuantLinear):
                continue
            name = f"model.language_model.layers.{idx}.{suffix}"
            assert (name in cmc) == (not name.endswith("mlp.down_proj"))
            convert_projection(mod,(text_scales[name],vision_scales[name],audio_scales[name]),cmc.get(name))
            visited.add(name)
    assert len(visited)==expected and visited==set(text_scales)
    return model
