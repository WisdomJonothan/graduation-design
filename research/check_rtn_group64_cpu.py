"""Check the RTN assets, real author quantizers, and prefill/decode with tiny CPU linears."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from qwen_vl_layout import projection_shapes
from rtn_group64 import ARMS, neutral_scales, read, validate_units, zero_bank


@torch.inference_mode()
def check(args):
    sys.path[:0] = list(map(str, (args.author, args.group_dir, args.stream_dir)))
    if args.deps:
        sys.path.append(str(args.deps))
    from eval_budget import configure
    from group_a4 import grouped
    from quantize.int_linear import QuantLinear
    from quantize.quantizer import UniformAffineQuantizer
    from stream_mas import convert_projection

    shapes = projection_shapes(read(args.model_config))
    template = torch.load(args.template_scales, map_location="cpu", weights_only=True)
    ones = neutral_scales(template, shapes)
    for layer, values in ones.items():
        for key, value in values.items():
            original = template[layer][key]
            assert value.shape == original.shape and value.dtype == original.dtype and torch.all(value == 1)
    bank = zero_bank(shapes)["vision"]
    assert len(bank) == 216 and len(shapes) == 252
    assert all(record["L"].shape == (shapes[name][1], 0) and record["R"].shape == (0, shapes[name][0])
               for name, record in bank.items())
    assert sum(t.numel() * t.element_size() for entry in bank.values() for t in entry.values()) == 0
    weight_settings = dict(n_bits=4, symmetric=True, dynamic_method="per_channel", group_size=0, per_channel_axes=[0])
    act_settings = dict(n_bits=4, symmetric=True, dynamic_method="per_token")
    torch.manual_seed(31)
    original = nn.Linear(128, 64, bias=False).to(torch.bfloat16)
    reference_w = UniformAffineQuantizer(**weight_settings)(original.weight)
    ref_act = UniformAffineQuantizer(**act_settings)
    value = torch.randn(1, 3, 128, dtype=torch.bfloat16)
    value[..., :32] *= 25
    image = torch.zeros_like(value, dtype=torch.bool)
    image[:, 0] = True
    text = ~image
    identity = torch.arange(128)
    fitted_t, fitted_i = torch.randperm(128), torch.randperm(128)
    comparisons = {}
    for arm in ARMS:
        module = QuantLinear(original, weight_settings, act_settings, mode="infer")
        module.inference_mode = "split_scales"
        factors = zero_bank({"q_proj": (64, 128)})["vision"]["q_proj"]
        convert_projection(module, [torch.ones(128, dtype=torch.bfloat16)] * 3, factors)
        assert torch.equal(module.q_weight, reference_w)
        live = nn.ModuleDict({"q_proj":module})
        modal = arm == "modal64"
        order_t = fitted_t if modal else identity
        order_i = fitted_i if modal else identity
        assigned = configure(live, {"q_proj":64}, {"q_proj":{"text":order_t,"image":order_i}},
                             2, {"q_proj":(64,128)}, separate_orders=modal)
        validate_units(assigned, 16 if arm == "w4a16" else 4)
        expected_q = value if arm == "w4a16" else torch.where(image,
                    grouped(value, ref_act, order_i), grouped(value, ref_act, order_t))
        actual = module(value, multi_modal_mask=(None, image, text))
        assert torch.equal(actual, F.linear(expected_q, reference_w)), arm
        decode = value[:, 1:2].contiguous()
        expected_decode = decode if arm == "w4a16" else grouped(decode, ref_act, order_t)
        assert torch.equal(module(decode), F.linear(expected_decode, reference_w)), arm
        comparisons[arm] = actual
    assert not torch.equal(comparisons["modal64"], comparisons["contiguous64"])
    assert not torch.equal(comparisons["contiguous64"], comparisons["w4a16"])
    return {"scope":"CPU regression; no full model or GPU", "real_template_layers":len(ones),
            "real_template_scales":sum(len(row) for row in ones.values()), "decoder_projections":len(shapes),
            "zero_rank_slots":len(bank), "factor_bytes":0, "W4_equal_to_author":True,
            "three_arms_exact_prefill_and_decode":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("author", "group-dir", "stream-dir", "model-config", "template-scales"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--deps", type=Path)
    torch.set_num_threads(2)
    print(json.dumps(check(parser.parse_args()), indent=2))
