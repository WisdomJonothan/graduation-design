"""CPU checks against the unmodified author QuantLinear and explicit per-block reference."""

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from prepare_contiguous64_overlay import build_overlay


def independent_blocks(q, modality, value, *, group_width=64):
    return torch.cat([q(block) for block in value.split(group_width, dim=-1)], dim=-1)


def check_ste(quantizer_type, grouped):
    q = quantizer_type(n_bits=4, symmetric=True, dynamic_method="per_token")
    x = torch.randn(5, 128, dtype=torch.float64)
    x[0] = 0
    x[1] *= 1e-7
    x[2, 14] = 90000
    x.requires_grad_()
    g = torch.randn_like(x)
    y = grouped(q, "vision", x)
    (dx,) = torch.autograd.grad((y * g).sum(), x)
    blocks = x.detach().reshape(-1, 64)
    upstream = g.reshape_as(blocks)
    peak = blocks.abs().amax(-1, keepdim=True)
    step = (peak / 7).clamp(1e-5, 1e4)
    normalized = blocks / step
    raw_codes = normalized.round() + 7
    signed = raw_codes.clamp(0, 15) - 7
    inside = ((raw_codes >= 0) & (raw_codes <= 15)).double()
    scale_active = (peak / 7 > 1e-5) & (peak / 7 < 1e4)
    # Nonzero non-saturated groups use unique extrema. Zero groups hit the scale floor.
    scale_grad = (blocks.abs() == peak).double() * blocks.sign() * scale_active / 7
    expected = upstream * inside + scale_grad * (upstream * (signed - inside * normalized)).sum(
        -1, keepdim=True
    )
    torch.testing.assert_close(y.detach(), (signed * step).reshape_as(x), rtol=0, atol=0)
    error = (dx - expected.reshape_as(x)).abs().max().item()
    if error > 1e-11:
        raise AssertionError(f"Wrong analytic STE gradient: {error}")
    return error


def modules(original, overlay):
    base = torch.nn.Linear(128, 12, bias=True, dtype=torch.bfloat16)
    base.requires_grad_(False)
    weight = dict(n_bits=4, symmetric=True, dynamic_method="per_channel", group_size=0)
    act = dict(n_bits=4, symmetric=True, dynamic_method="per_token")
    state = torch.get_rng_state()
    models = [
        klass(copy.deepcopy(base), weight, act, support_training=True) for klass in (original, overlay)
    ]
    if not torch.equal(torch.get_rng_state(), state):
        raise AssertionError("QuantLinear construction consumed RNG")
    for model in models:
        with torch.no_grad():
            for j, name in enumerate(("text", "vision", "audio"), 1):
                scale = torch.linspace(0.4 + j / 10, 1.8 + j / 5, 128, dtype=torch.bfloat16)
                scale[:2] = 0.0001 * j
                getattr(model, name + "_smooth_scale").copy_(scale)
            # Fixed, nonzero CMC tensors test the native unquantized compensation input in inference.
            model.q_weight = model.weight_quantizer(model.weight * model.text_smooth_scale).detach()
            left = torch.linspace(-0.07, 0.08, 128 * 2, dtype=torch.bfloat16).reshape(128, 2)
            right = torch.linspace(0.05, -0.03, 2 * 12, dtype=torch.bfloat16).reshape(2, 12)
            model.Lv, model.Rv = left, right
            model.La, model.Ra = -left, right
        model.set_quant_state(weight_quant=True, act_quant=True)
    if models[0].state_dict().keys() != models[1].state_dict().keys():
        raise AssertionError("The patch added persistent state")
    for k, v in models[0].state_dict().items():
        assert torch.equal(v, models[1].state_dict()[k]), k
    return models


def outcomes(model, value, mask, upstream):
    model.zero_grad(set_to_none=True)
    x = value.detach().clone().requires_grad_()
    state = torch.get_rng_state()
    out = model(x, multi_modal_mask=mask)
    (out * upstream).sum().backward()
    if not torch.equal(torch.get_rng_state(), state):
        raise AssertionError("Forward/backward unexpectedly consumed RNG")
    grads = {"input": x.grad, **{k: p.grad for k, p in model.named_parameters()}}
    return (out.detach(), {k: None if v is None else v.clone() for k, v in grads.items()})


def identical(a, b):
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    assert a[1].keys() == b[1].keys()
    for k, g in a[1].items():
        if g is None:
            assert b[1][k] is None
        else:
            assert torch.isfinite(g).all(), k
            torch.testing.assert_close(g, b[1][k], rtol=0, atol=0, msg=f"gradient mismatch: {k}")


def run(author, overlay_path):
    manifest = build_overlay(author, overlay_path)
    assert build_overlay(author, overlay_path) == manifest
    # Read the original class directly. Its unmodified quantizer is byte-identical in the overlay.
    sys.path.insert(0, str(overlay_path))
    from quantize import int_linear
    from quantize.quantizer import UniformAffineQuantizer

    old_file = author / "quantize/int_linear.py"
    spec = importlib.util.spec_from_file_location("original_mas_quant_linear", old_file)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.manual_seed(2)
    torch.set_num_threads(1)
    group = int_linear.quantize_activation
    analytic_error = check_ste(UniformAffineQuantizer, group)
    with patch.dict(os.environ, {"inference_mode": "split_scales"}):
        author_linear, patched = modules(old.QuantLinear, int_linear.QuantLinear)
    value = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    value[:, :, :2] *= 0.001
    upstream = torch.randn((1, 4, 12), dtype=torch.bfloat16)
    # Include a zero audio branch (visual-language data), and a mixed example exercising all three.
    positions = torch.arange(4).view(1, 4, 1).expand_as(value)
    cases = {
        "mixed": (value, (positions == 0, positions == 1, positions >= 2), upstream),
        "vl": (value, (None, positions < 2, positions >= 2), upstream),
        "unmasked": (value, None, upstream),
        "single_token": (
            value[:, :1],
            tuple(m[:, :1] for m in (positions == 0, positions == 1, positions >= 2)),
            upstream[:, :1],
        ),
    }
    signals = {}
    for mode in ("train", "infer"):
        author_linear.mode = patched.mode = mode
        for case, (x, mask, g) in cases.items():
            native = outcomes(author_linear, x, mask, g)
            with patch.object(
                int_linear,
                "quantize_activation",
                lambda q, mod, z: group(q, mod, z, group_width=z.shape[-1]),
            ):
                identical(native, outcomes(patched, x, mask, g))
            observed = {}

            def observe(q, mod, z):
                if mod in observed:
                    raise AssertionError(f"Duplicate named modality call {mod}")
                observed[mod] = z.detach().clone()
                return group(q, mod, z)

            with patch.object(int_linear, "quantize_activation", observe):
                candidate = outcomes(patched, x, mask, g)
            with patch.object(int_linear, "quantize_activation", independent_blocks):
                identical(candidate, outcomes(patched, x, mask, g))
            expected = (torch.zeros_like(x, dtype=torch.bool),) * 2 + (
                torch.ones_like(x, dtype=torch.bool),
            )
            if mask is not None and x.shape[1] != 1:
                expected = (
                    mask[0] if mask[0] is not None else torch.zeros_like(x, dtype=torch.bool),
                    mask[1],
                    mask[2],
                )
            assert set(observed) == {"text", "vision", "audio"}
            for name, active in zip(("audio", "vision", "text"), expected):
                scale = getattr(patched, name + "_smooth_scale").detach()
                if mode == "train":
                    scale = scale + torch.tensor(1e-5, dtype=torch.bfloat16)
                reference = torch.where(active, x, torch.zeros_like(x)) / scale
                torch.testing.assert_close(observed[name], reference, rtol=0, atol=0)
            signals[mode + "/" + case] = float((candidate[0].float() - native[0].float()).abs().max())
    if not all(v > 0 for v in signals.values()):
        raise AssertionError("Group64 did not change an active projection relative to full-width A4")
    return {
        "device": "cpu",
        "group64_vs_separate_64_channel_blocks_output_input_and_scale_grads_exact": True,
        "full_width_vs_original_author_output_input_and_scale_grads_exact": True,
        "rng_preserved": True,
        "state_dict_keys_and_initial_values_unchanged": True,
        "bf16_training_epsilon_and_inference_without_epsilon_verified": True,
        "audio_vision_text_routing_and_single_token_fallback_verified": True,
        "analytic_ste_float64_max_abs_error": analytic_error,
        "group64_vs_full_width_max_output_diff": signals,
        "author_tree_sha256": manifest["author_tree_sha256"],
        "overlay_tree_sha256": manifest["overlay_tree_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        result = run(args.author.resolve(), Path(temp) / "overlay")
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(content)
    print(content)


if __name__ == "__main__":
    main()
