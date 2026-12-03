"""Attach author decoder wrappers with the frozen scales before streaming rotated weights."""
import torch


@torch.no_grad()
def install_shells(model, low_rank_adapters, text_scales, vision_scales, audio_scales, args):
    from models.int_qwen_vl_layer import QuantQwenDecoderLayerV2
    from quantize.int_linear import QuantLinear

    assert args.mode == "infer" and args.rank == 0 and args.quantize
    layers = model.model.language_model.layers
    visited = set()
    for i in range(len(layers)):
        layer = QuantQwenDecoderLayerV2(model.config, layers[i], args, layer_idx=i).to("cuda")
        layers[i] = layer
        layer.set_quant_state(weight_quant=True, act_quant=True)
        for suffix, projection in layer.named_modules():
            if isinstance(projection, QuantLinear):
                key = f"model.language_model.layers.{i}.{suffix}"
                projection.text_smooth_scale = text_scales[key]
                projection.vision_smooth_scale = vision_scales[key]
                projection.audio_smooth_scale = audio_scales[key]
                visited.add(key)
    assert len(visited) == 196 and visited == set(text_scales) == set(vision_scales) == set(audio_scales)
    return model
