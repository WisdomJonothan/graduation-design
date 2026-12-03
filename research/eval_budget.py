"""Run frozen W4A4 width assignments through the MASQuant evaluator."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

import torch

from fit_widths import WIDTHS, checkpoint_scales, sha256, write_json
from qwen_vl_layout import projection_shapes, scale_counts


METHODS = ("uniform128", "shuffle", "pooled", "modality_equal", "conditional", "group64-text", "group64-modal")


def configure(model, selected, mappings, expected, shapes, conditional=False, separate_orders=False):
    from group_a4 import grouped
    from quantize.int_linear import QuantLinear

    modules = [(name, module) for name, module in model.named_modules() if isinstance(module, QuantLinear)]
    names = {name for name, _ in modules}
    widths = selected if conditional else dict.fromkeys(("text", "image"), selected)
    if (names != set(shapes) or names != set(mappings) or set(widths) != {"text", "image"}
            or any(set(w) != names for w in widths.values())):
        raise RuntimeError("Width and permutation maps must cover the live decoder projections")
    assert all((m.out_features, m.in_features) == shapes[n] for n, m in modules)
    for kind, assignment in widths.items():
        if any(width not in WIDTHS or shapes[name][1] % width for name, width in assignment.items()):
            raise ValueError(f"Invalid group widths for {kind}")
        if sum(shapes[name][1] // width for name, width in assignment.items()) != expected:
            raise RuntimeError(f"The runtime scale count for {kind} does not match the frozen budget")

    def install_one(name, module):
        q = module.act_quantizer
        if q.n_bits != 4 or not q.symmetric or module.weight_quantizer.n_bits != 4 or q._forward_pre_hooks:
            raise RuntimeError(f"Expected fresh symmetric W4A4 quantizers at {name}")
        text_width, image_width = (widths[kind][name] for kind in ("text", "image"))
        if name.endswith(".down_proj") and text_width != image_width:
            raise ValueError(f"Projection without a modality mask requires one width: {name}")

        def ordering(kind):
            order = mappings[name][kind].to(module.q_weight.device)
            inverse = torch.argsort(order)
            if not torch.equal(order[inverse], torch.arange(module.in_features, device=order.device)):
                raise RuntimeError(f"Invalid {kind} permutation at {name}")
            return order, inverse

        text_order = ordering("text")
        image_order = ordering("image") if separate_orders else text_order
        text_configuration = (text_width, *text_order)
        image_configuration = (image_width, *image_order)
        author_quantize = q.forward

        if text_width == image_width and torch.equal(text_order[0], image_order[0]):
            def forward(self, value):
                return grouped(value, author_quantize, text_order[0], group=text_width, inverse=text_order[1])
        else:
            prefill = False
            phase = 0

            def start(_module, args):
                nonlocal prefill, phase
                prefill = args[0].shape[1] != 1
                phase = 0

            def finish(_module, _args, _output):
                if prefill and phase != 3:
                    raise RuntimeError(f"Unexpected quantizer call sequence at {name}")

            def forward(self, value):
                nonlocal phase
                # The author evaluates the audio, vision and text branches in that order.
                # Only the text branch can be nonzero during single-token decoding.
                width, order, inverse = image_configuration if prefill and phase == 1 else text_configuration
                if prefill:
                    phase += 1
                return grouped(value, author_quantize, order, group=width, inverse=inverse)

            module.register_forward_pre_hook(start)
            module.register_forward_hook(finish)

        q.forward = types.MethodType(forward, q)

    assert all((m.Lv is None) == n.endswith(".down_proj") for n, m in modules)
    for name, module in modules:
        install_one(name, module)
    return modules


@torch.inference_mode()
def verify_generation(model, model_path, cache, modules):
    from transformers import AutoTokenizer

    data = torch.load(cache, map_location="cpu", weights_only=False)
    image = {k: v.cuda() for k, v in data[0].items() if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    text = {k: v.cuda() for k, v in tokenizer("Read this: apples and oranges.", return_tensors="pt").items()}
    trace = {}

    def observe(name):
        def hook(module, args):
            trace.setdefault(name, []).append(args[0].shape[1])
        return hook

    handles = [m.register_forward_pre_hook(observe(n)) for n, m in modules]
    result = {}
    try:
        for label, inputs in (("image_text", image), ("text_only", text)):
            trace.clear()
            value = model.generate(**inputs, do_sample=False, use_cache=True, min_new_tokens=4, max_new_tokens=4,
                                   eos_token_id=151645, return_dict_in_generate=True, output_scores=True)
            prompt = inputs["input_ids"].shape[-1]
            expected = [prompt, 1, 1, 1]
            if len(trace) != len(modules) or any(sequence != expected for sequence in trace.values()):
                raise RuntimeError(f"Unexpected prefill/decode projection coverage: {label}")
            if any(torch.isnan(logits).any() for logits in value.scores):
                raise FloatingPointError(f"NaN during {label} verification")
            result[label] = {"prefix_tokens": prompt, "decode_steps": 3, "projections": len(trace),
                             "generated_ids": value.sequences[0, prompt:].cpu().tolist()}
    finally:
        for handle in handles:
            handle.remove()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--fit-dir", choices=("fit", "fit-population"), default="fit")
    parser.add_argument("--conditional-widths", type=Path)
    parser.add_argument("--dataset", choices=("textvqa", "ocrbench", "vizwiz", "docvqa"), default="textvqa")
    parser.add_argument("--vizwiz", type=Path, help="Root of the frozen VizWiz validation subset")
    parser.add_argument("--docvqa", type=Path, help="Root of the frozen DocVQA validation subset")
    parser.add_argument("--rank", type=float, choices=(.05, .1, .2), default=.2)
    parser.add_argument("--rank-map", type=Path)
    parser.add_argument("--fast-decode", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--scales", type=Path)
    parser.add_argument("--cmc", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-cap-mib", type=int, default=12800)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if (args.method == "conditional") != (args.conditional_widths is not None):
        parser.error("Pass --conditional-widths exactly when using --method conditional")
    if args.rank_map is not None and (args.method != "group64-modal" or args.rank != .05):
        parser.error("A fitted rank map requires --method group64-modal --rank .05")
    root, work, out = args.root.resolve(), args.work.resolve(), args.output.resolve()
    torch.set_num_threads(4)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_cap_mib * 2**20 / total))
    sys.path[:0] = [str(root), str(root / "author/masquant"),
                    str(work.parent / "masquant-stream-infer-20261201")]
    os.environ.update(inference_mode="split_scales", DECODE_CACHE="1", EOS_BIAS="0", HF_HUB_OFFLINE="1")
    import main as author
    width_path = work / args.fit_dir / "widths.json"
    fit = json.loads(width_path.read_text())
    conditional_path = args.conditional_widths.resolve() if args.conditional_widths else None
    conditional = None
    if conditional_path is not None:
        conditional = json.loads(conditional_path.read_text())
        if conditional["source_width_map_sha256"] != sha256(width_path):
            raise ValueError("The conditioned widths were fitted with a different common-width experiment")
        if conditional["scale_budget_per_modality"] != dict.fromkeys(("text", "image"), fit["scale_budget"]):
            raise ValueError("The conditioned widths do not preserve the common per-token scale budget")
    model_path = Path(fit["trace_config"]["model"])
    shapes = projection_shapes(fit["trace_config"]["model_config"])
    net = {252: "qwen2.5-vl-3b", 196: "qwen2.5-vl-7b"}[len(shapes)]
    if net.endswith("7b") and not (args.scales and args.cmc and args.mapping):
        parser.error("7B requires its matching A8 scales, CMC, and text permutation")
    scale_path = args.scales.resolve() if args.scales else checkpoint_scales(root, 8)[0]
    cmc = args.cmc.resolve() if args.cmc else root / "results/w4a8-work/cmc-rank02.pt"
    mapping_path = args.mapping.resolve() if args.mapping else work.parent / "masquant-group64-20261201/mapping.pt"
    mappings = torch.load(mapping_path, map_location="cpu", weights_only=True)
    assert fit["scale_sha256"] == sha256(scale_path) == mappings["metadata"]["scale_sha256"]
    assert sha256(mapping_path) == fit["mapping_sha256"]
    assert str(cmc) == mappings["metadata"]["cmc"]
    rank_map_path = args.rank_map.resolve() if args.rank_map else None
    rank_map = None
    if rank_map_path is not None:
        rank_map = json.loads(rank_map_path.read_text())
        source = rank_map["source"]
        if (source["cmc"] != str(cmc) or source["scales_sha256"] != fit["scale_sha256"]
                or source["permutation_sha256"] != fit["mapping_sha256"] or source["cmc_sha256"] != sha256(cmc)):
            raise ValueError("The fitted ranks require different calibration or CMC factors")
    if args.dataset == "vizwiz" and args.vizwiz is None:
        parser.error("VizWiz requires the frozen validation subset")
    docvqa = args.docvqa.resolve() if args.docvqa else None
    if args.dataset == "docvqa" and docvqa is None:
        parser.error("DocVQA requires the frozen validation subset")
    out.mkdir(parents=True, exist_ok=False)
    if args.dataset == "textvqa":
        if args.plan is None:
            parser.error("TextVQA requires a manifest")
        plan = args.plan.resolve()
        ids = json.loads(plan.read_text())["original_doc_ids"]
        if sorted(set(ids)) != ids:
            raise ValueError("Expected a sorted, unique TextVQA plan")
        os.environ["STUDY_QUESTION_PLAN"] = str(plan)
        (out / "evaluation-plan.json").write_bytes(plan.read_bytes())

    def evaluate(llm, config, logger):
        model = llm.model.cuda().eval()
        if args.method.startswith("group64"):
            scale_budget = scale_counts(shapes)[64]
            if args.fast_decode or len(shapes) != 252:
                modules = configure(model, dict.fromkeys(shapes, 64), mappings["mappings"], scale_budget, shapes,
                                    separate_orders=args.method == "group64-modal")
            else:
                from group_a4 import install

                entries = mappings["mappings"]
                variant = "modal"
                if args.method == "group64-text":
                    entries = {name: {**entry, "shared": entry["text"]} for name, entry in entries.items()}
                    variant = "shared"
                modules = install(model, variant, entries)
                assert sum(module.in_features // 64 for _, module in modules) == scale_budget
        else:
            selected = conditional["modality_specific_widths"] if conditional else fit["methods"][args.method]
            scale_budget = fit["scale_budget"]
            modules = configure(model, selected, mappings["mappings"], scale_budget, shapes,
                                conditional=conditional is not None)
        factor_bytes = sum(factor.numel() * factor.element_size() for _, module in modules
                           for factor in (module.Lv, module.Rv) if factor is not None)
        record = {"method": args.method, "fit": args.fit_dir, "dataset": args.dataset, "mode": "W4A4 simulated",
                  "scales_per_token": scale_budget, "width_map_sha256": sha256(conditional_path or width_path),
                  "smoothing_sha256": fit["scale_sha256"], "mapping_sha256": fit["mapping_sha256"],
                  "cmc": str(cmc), "rank_ratio": args.rank, "cmc_bf16_bytes": factor_bytes,
                  "dtype": str(model.dtype), "eos_bias": 0,
                  "max_new_tokens": 32 if args.dataset == "docvqa" else 128,
                  "weight_loader": "validated streaming conversion"}
        if conditional:
            record["scales_per_active_token_by_modality"] = conditional["scale_budget_per_modality"]
            record["common_width_map_sha256"] = conditional["source_width_map_sha256"]
        if rank_map:
            if factor_bytes != rank_map["budget_bf16_bytes"]:
                raise ValueError("The per-projection ranks changed the BF16 CMC budget")
            record["cmc_rank_map_sha256"] = sha256(rank_map_path)
            record["cmc_rank_strategy"] = "per-projection ranks under the uniform 0.05 size"
        if args.verify:
            record["smoke"] = verify_generation(model, model_path, Path(fit["trace_config"]["cache"]), modules)
        if args.fast_decode and len(shapes) == 252:
            from decode_fast import install, validate

            data = torch.load(Path(fit["trace_config"]["cache"]), map_location="cpu", weights_only=False)
            fixtures = [{k: v for k, v in data[i].items()
                         if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")} for i in (0, 1, 39, 119)]
            state = install(model)
            record["fast_decode"] = validate(model, state, fixtures, out / "decode-equivalence")
        write_json(out / "budget-run.json", record)
        t0 = time.perf_counter()
        if args.dataset == "textvqa":
            from textvqa_by_manifest import evaluate_model
            evaluate_model(model_path, model, out, len(ids))
            rows = [json.loads(line) for line in (out / "per_question_scores.jsonl").read_text().splitlines()]
            if [r["original_doc_id"] for r in rows] != ids:
                raise RuntimeError("TextVQA question coverage differs from manifest")
        elif args.dataset == "vizwiz":
            from vizwiz_eval import evaluate_model

            evaluate_model(model_path, model, out, args.vizwiz.resolve())
        elif args.dataset == "docvqa":
            from docvqa_eval import evaluate_model

            evaluate_model(model_path, model, out, docvqa)
        else:
            from ocr_full_candidate import evaluate_model
            evaluate_model(model_path, model, out)
        record.update(seconds=time.perf_counter() - t0,
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                      failures=len((out / "failures.jsonl").read_text().splitlines()))
        if record["failures"]:
            raise RuntimeError(f"Found {record['failures']} failed items, see {out}")
        write_json(out / "done.json", record)

    author.evaluate = evaluate
    sys.argv = ["infer_mas.py", "--model", str(model_path), "--net", net, "--mode", "infer",
                "--wbits", "4", "--abits", "4", "--quantize", "--LR", "--rank", ".2", "--quant_cmc", "0",
                "--scales_path", str(scale_path), "--save_low_rank_adapters", str(cmc),
                "--output_dir", str(out / "loader")]
    source = root / "author/masquant/infer_mas.py"
    code = source.read_text()
    rewrites = {
        "from quantize.infer_quant import mas_quantize_model":
            "from stream_mas import mas_quantize_model",
        "torch.load(save_low_rank_adapters)": "read_cmc(save_low_rank_adapters)",
    }
    for original, replacement in rewrites.items():
        if code.count(original) != 1:
            raise RuntimeError(f"Unexpected author entry point, cannot replace {original}")
        code = code.replace(original, replacement)
    from stream_mas import read_cmc
    from cmc_rank_replay import truncate, truncate_by_rank

    def read_factors(path):
        bank = read_cmc(path)
        if rank_map:
            bank["vision"] = truncate_by_rank(bank["vision"], rank_map["rank_map"])
        elif args.rank != .2:
            bank["vision"] = truncate(bank["vision"], args.rank)
        return bank

    os.chdir(source.parent)
    exec(compile(code, str(source), "exec"), {"__name__": "__main__", "__file__": str(source), "read_cmc": read_factors})


if __name__ == "__main__":
    main()




