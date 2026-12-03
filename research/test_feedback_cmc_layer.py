"""Run the published six-projection arithmetic and the new inference patch on the real first K projection."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from feedback_cmc_runtime import SingleLayer, attach, feedback_coefficients, patched_forward, reference_cases, require


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("author", "group-dir", "model", "scales", "fixture", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    sys.path[:0] = [str(a.author), str(a.group_dir)]
    from quantize.int_linear import QuantLinear
    from fit_widths import active_scales, load_weight
    from eval_budget import configure
    from probe_cmc_output_feedback import orth_rows, feedback_coefficients as probe_coefficients
    from safetensors import safe_open

    torch.set_num_threads(6)
    require(hashlib.sha256(a.fixture.read_bytes()).hexdigest() ==
            "73e89492a028a6e47ad252fde7159b674c900e06d4afcf82579348ac409043d8", "Wrong first-K CMC fixture")
    require(hashlib.sha256(a.scales.read_bytes()).hexdigest() ==
            "7ba53f1ef4f3c5d0aa110c1a8099013eee114a3caf1c64613babdde8c973d638", "Wrong original A8 scales")
    f = torch.load(a.fixture, map_location="cpu", weights_only=True)
    name = f["name"]
    require(name == "model.language_model.layers.0.self_attn.k_proj" and int(f["rank"]) == 32, "Wrong reference layer")
    index = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]
    w = load_weight(a.model, index, name, "cpu")
    bias_key = name.replace("model.language_model.", "model.") + ".bias"
    with safe_open(a.model / index[bias_key], framework="pt", device="cpu") as shard:
        bias = shard.get_tensor(bias_key)
    n, k = w.shape
    require((n,k) == (256,2048) and bias.shape == (n,), "Expected true biased 3B attention K")
    layer = QuantLinear(torch.nn.Linear(k, n, bias=False, device="meta", dtype=torch.bfloat16),
                        dict(n_bits=4, symmetric=True, dynamic_method="per_channel", per_channel_axes=[0], group_size=0),
                        dict(n_bits=4, symmetric=True, dynamic_method="per_token"), mode="infer")
    layer.inference_mode = "split_scales"
    layer.bias = bias
    layer.text_smooth_scale, layer.vision_smooth_scale = active_scales(
        torch.load(a.scales, map_location="cpu", weights_only=True), name, w
    )
    layer.q_weight = layer.weight_quantizer(w * layer.text_smooth_scale)
    saved_main = layer.q_weight.clone()
    layer.Lv, layer.Rv = f["L"], f["R"]
    layer.set_quant_state(True, True)
    orders = {"text": f["text_order"], "image": f["image_order"]}
    configure(SingleLayer(name, layer), {name:64}, {name:orders}, k//64, {name:(n,k)}, separate_orders=True)
    original = reference_cases(layer, orders, False)
    pair = feedback_coefficients(w, f["R"])
    v, ratio = orth_rows(f["R"])
    _, previous_pair, _ = probe_coefficients(w, v)
    require(all(torch.equal(x,y) for x,y in zip(pair, previous_pair)), "Coefficient mismatch against six-projection code")
    attach(layer, pair, patched_forward(QuantLinear))
    candidate = reference_cases(layer, orders, True)
    require(torch.equal(layer.q_weight, saved_main), "Main fake-quantized weight changed")
    report = {"device":"cpu","layer":name,"frozen_real_checkpoint_weights_scales_orders_cmc":True,
              "minimal_fixture_sha256":hashlib.sha256(a.fixture.read_bytes()).hexdigest(),"real_bias":True,
              "real_rank":32,"old_R_min_over_max_singular_value":ratio,
              "physical_weight_times_reference_QR_coefficients_bitwise_equal":True,
              "main_weight_bitwise_unchanged":True,"original":original,"feedback":candidate,
              "correction_bytes_each":sum(t.untyped_storage().nbytes() for t in pair),
              "fixture_input":"Six deterministic physical token rows; mixed three vision/three text, pure text and decode"}
    with a.output.open("x",encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
