"""Validate packed W4A4 projection arithmetic on saved Qwen-VL activations."""

import argparse
import json
from pathlib import Path
from statistics import median
import struct

import torch
import torch.nn.functional as F

from fit_widths import active_scales, checkpoint_scales, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes, scale_counts


def quantize(raw, quantizer):
    dequantized = quantizer(raw)
    scale = quantizer.scale
    zero = quantizer.round_zero_point
    assert quantizer.qmin == 0 and quantizer.qmax == 15 and zero is not None
    code = ((raw / scale).round() + zero).clamp(0, 15).to(torch.uint8)
    # The author casts elementwise dequantization back to the source dtype before GEMM.
    assert torch.equal((code.to(raw.dtype) - zero) * scale, dequantized)
    return code, scale, zero, dequantized


def pack(codes):
    assert codes.dtype == torch.uint8 and codes.shape[-1] % 2 == 0
    assert int(codes.max()) <= 15
    return codes[..., ::2] | (codes[..., 1::2] << 4)


def unpack(data):
    return torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)


def grouped_product(activation_packed, weight_packed, activation_scale, weight_scale, a_zero, w_zero):
    a = unpack(activation_packed).int() - a_zero.int()
    b = unpack(weight_packed).int() - w_zero[:, None].int()
    accumulated = torch.bmm(a.transpose(0, 1), b.transpose(0, 1).transpose(1, 2))
    scaled = (accumulated.float() * activation_scale.transpose(0, 1).float()).sum(dim=0)
    return scaled * weight_scale.flatten().float()


def write_fixture(path, a, w, a_scale, w_scale, a_zero, w_zero):
    if not ((a_zero == 7).all() and (w_zero == 7).all()):
        raise ValueError("CUDA prototype expects a zero point of seven")
    rows, groups, width = a.shape
    with path.open("xb") as stream:
        stream.write(struct.pack("<IIII", rows, w.shape[0], groups * width, width))
        for tensor in (a.transpose(0, 1), w.transpose(0, 1), a_scale.transpose(0, 1).float(), w_scale.float()):
            stream.write(tensor.contiguous().numpy().tobytes())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, help="Export CUDA reference inputs from one decoder projection")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    _, aq, wq = setup(args.root)
    capture = json.loads((args.traces / "capture.json").read_text())
    shapes = projection_shapes(capture["model_config"])
    model = Path(capture["model"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    files = [args.traces / f"sample-{i:03}.pt" for i in (0, 1, 39, 119)]
    traces = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in files]
    scale_path, scales = checkpoint_scales(args.root, 8)
    ordering = torch.load(args.mapping, map_location="cpu", weights_only=True)
    assert ordering["metadata"]["scale_sha256"] == sha256(scale_path)
    results = []
    if args.fixture_dir is not None:
        args.fixture_dir.mkdir(parents=True, exist_ok=False)
    for name, (_, in_dim) in shapes.items():
        layer = int(name.split(".layers.")[1].split(".")[0])
        if layer not in (0, 18, 35):
            continue
        export = args.fixture_dir is not None and layer == 18 and name.endswith("self_attn.q_proj")
        weights = load_weight(model, index, name, "cpu")[:256 if export else 64]
        text_scale, image_scale = active_scales(scales, name, weights)
        raw_w, w_scale, w_zero, original_w = quantize(weights * text_scale, wq)
        for kind, scale in (("text", text_scale), ("image", image_scale)):
            chunks = []
            for trace in traces:
                split = len(trace["image_positions"])
                z = trace["features"][name]
                chunks.append(z[split:split+4] if kind == "text" else z[:min(4, split)])
            order = ordering["mappings"][name][kind]
            for width in (64, 128, 256):
                raw_z = (torch.cat(chunks) / scale).index_select(-1, order).reshape(-1, in_dim // width, width)
                raw_a, a_scale, a_zero, original_a = quantize(raw_z, aq)
                ordered_w = raw_w.index_select(-1, order).reshape(-1, in_dim // width, width)
                p_a, p_w = pack(raw_a), pack(ordered_w)
                assert torch.equal(unpack(p_a), raw_a) and torch.equal(unpack(p_w), ordered_w)
                if export and width == 64:
                    write_fixture(args.fixture_dir / f"VL3B-layer18-q_proj-{kind}-width64.bin",
                                  raw_a, ordered_w, a_scale, w_scale, a_zero, w_zero)
                result = grouped_product(p_a, p_w, a_scale, w_scale, a_zero, w_zero)
                a_float = (raw_a.float() - a_zero.float()) * a_scale.float()
                w_float = (ordered_w.float() - w_zero[:, None].float()) * w_scale[:, None].float()
                reference = F.linear(a_float.flatten(1), w_float.flatten(1))
                torch.testing.assert_close(result, reference, rtol=1e-4,
                                           atol=2e-6 * max(1.0, float(reference.abs().max())))
                simulated = F.linear(original_a.flatten(1), original_w.index_select(-1, order)).float()
                rel = (result - simulated).norm() / simulated.norm().clamp_min(1e-9)
                results.append({"projection": name, "modality": kind, "width": width,
                                "relative_rms_from_bf16_fake_quant": float(rel), "rows": simulated.shape[0],
                                "outputs": simulated.shape[1], "byte_count": p_a.nbytes + p_w.nbytes,
                                "positive_centered_code_8": int((raw_a == 15).sum() + (raw_w == 15).sum())})
    channels = sum(inputs for _, inputs in shapes.values())
    total_weight_codes = sum(outputs*inputs for outputs, inputs in shapes.values())
    deviations = [r["relative_rms_from_bf16_fake_quant"] for r in results]
    data = {
        "scope": "CPU arithmetic validation on saved activations; original zero point and scale rounding",
        "tests": len(results), "roundtrip": "Exact four-bit packing and unpacking; INT32 product by activation group",
        "relative_rms_from_bf16_fake_quant": {"median": median(deviations), "max": max(deviations)},
        "logical_decoder_storage": {
            "packed_weight_payload_bytes": total_weight_codes // 2,
            "bf16_weight_scale_bytes": 2 * sum(outputs for outputs, _ in shapes.values()),
            "one_token_packed_activation_bytes_summed_over_projections": channels // 2,
            "bf16_scale_bytes_summed_over_projections": {str(k): 2*v for k, v in scale_counts(shapes).items()},
        },
        "per_case": results,
    }
    write_json(args.output, data)
    print(json.dumps({k: v for k, v in data.items() if k != "per_case"}), flush=True)


if __name__ == "__main__":
    main()
