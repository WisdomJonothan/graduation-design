"""Count resident tensor storage in the frozen author's BF16 fake-quantization path."""
import json
from pathlib import Path


def count(root):
    cfg = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())
    h, i, n = (cfg[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    k = h // cfg["num_attention_heads"] * cfg["num_key_value_heads"]
    layers = {"self_attn.q_proj":(h,h),"self_attn.k_proj":(h,k),"self_attn.v_proj":(h,k),
              "self_attn.o_proj":(h,h),"mlp.up_proj":(h,i),"mlp.gate_proj":(h,i),"mlp.down_proj":(i,h)}
    names = {f"model.layers.{j}.{name}.weight" for name in layers for j in range(n)}
    assert names.issubset(index["weight_map"])
    main = n * sum(a*b for a,b in layers.values())
    ranks = {name:max(32,int(.2*min(a,b))) for name,(a,b) in layers.items() if name != "mlp.down_proj"}
    cmc = n*sum(ranks[name]*(a+b) for name,(a,b) in layers.items() if name in ranks)
    base = index["metadata"]["total_size"]
    gib = 1024**3
    return {"decoder_layers":n,"main_matrices":len(names),"cmc_branches":n*len(ranks),"cmc_ranks":ranks,
            "main_weight_numel":main,"cmc_numel":cmc,"full_bf16_index_gib":base/gib,"duplicate_qweight_gib":2*main/gib,
            "decoder_weights_and_qweights_alone_gib":4*main/gib,"cmc_bf16_gib":2*cmc/gib,
            "cmc_fp64_file_payload_gib":8*cmc/gib,"steady_state_weight_lower_bound_gib":(base+2*(main+cmc))/gib,
            "after_releasing_decoder_originals_weight_lower_bound_gib":(base+2*cmc)/gib}


here = Path(__file__).parent
report = {"3B":count(Path("D:/MASQuant复现/models/Qwen2.5-VL-3B-Instruct")),"7B":count(here),
          "observed_3b_processes_mib": {"2026-12-01 21:24 CST A4 clipping study PID 507045":14328,
                                        "2026-12-01 21:24 CST run_quant_control PID 3807488":18516},
          "capacity_mib":24576,"source_commit":"3d32ae427eec57166ea67f3018cd4568be84496f"}
(here/"weight-memory.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
