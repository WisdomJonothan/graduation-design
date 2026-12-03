"""Derive the Qwen2.5-VL projection shapes and logical grouping costs from config."""

import argparse
import json
from pathlib import Path


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def projection_shapes(config):
    if config["model_type"] != "qwen2_5_vl":
        raise ValueError("Expected Qwen2.5-VL")
    text = config.get("text_config") or config
    dim, intermediate = text["hidden_size"], text["intermediate_size"]
    head_dim = text.get("head_dim") or dim // text["num_attention_heads"]
    query = text["num_attention_heads"] * head_dim
    kv = text["num_key_value_heads"] * head_dim
    shapes = ((query, dim), (kv, dim), (kv, dim), (dim, query),
              (intermediate, dim), (intermediate, dim), (dim, intermediate))
    return {f"model.language_model.layers.{layer}.{suffix}": shape
            for layer in range(text["num_hidden_layers"]) for suffix, shape in zip(PROJECTIONS, shapes)}


def scale_counts(shapes, widths=(64, 128, 256)):
    counts = {}
    for width in widths:
        if any(inputs % width for _, inputs in shapes.values()):
            raise ValueError(f"Width {width} does not divide all inputs")
        counts[width] = sum(inputs // width for _, inputs in shapes.values())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("weights_index", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    index = json.loads(args.weights_index.read_text(encoding="utf-8"))["weight_map"]
    shapes = projection_shapes(cfg)
    if any(name.replace("model.language_model.", "model.") + ".weight" not in index for name in shapes):
        raise ValueError("Projection geometry differs from weight index")
    compensated = {k: v for k, v in shapes.items() if not k.endswith(".down_proj")}
    costs = {str(r): 2 * sum(max(32, int(min(ins, outs) * r)) * (ins + outs)
                             for outs, ins in compensated.values())
             for r in (.05, .1, .2)}
    summary = {"layers": len(shapes) // len(PROJECTIONS), "projections": len(shapes),
               "compensated_projections": len(compensated), "scales_per_token": scale_counts(shapes),
               "bf16_cmc_bytes": costs, "bf16_fake_quant_decoder_weight_bytes":
                   2 * sum(ins * outs for outs, ins in shapes.values()),
               "text_order_plus_inverse_int64_bytes": 2 * 8 * sum(ins for _, ins in shapes.values())}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

