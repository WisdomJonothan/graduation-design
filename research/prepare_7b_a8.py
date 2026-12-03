"""Build the matching 7B CMC and text-only permutation for an A8 MAS checkpoint."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

import torch

from qwen_vl_layout import projection_shapes, scale_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    root, work, model, scales, cache = (p.resolve() for p in (args.root, args.work, args.model, args.scales, args.cache))
    assert json.loads((model / "READY.json").read_text())["remote_verified"]
    layout = projection_shapes(json.loads((model / "config.json").read_text()))
    assert len(layout) == 196 and scale_counts(layout)[128] == 8848
    author_dir = root / "author/masquant"
    sys.path[:0] = [str(author_dir), str(root), str(work.parent / "masquant-stream-infer-20261201")]
    os.environ.update(inference_mode="split_scales", HF_HUB_OFFLINE="1")
    import main as author_main
    from group_a4 import EnergyCollector
    from quantize import infer_quant, svd_utils
    from quantize.int_linear import QuantLinear
    from stream_mas import mas_quantize_model

    # Use the unchanged author SVD, retaining completed factors on CPU as in the 7B validation.
    solve = svd_utils.modality_err_low_rank_decomposition
    code = inspect.getsource(solve)
    assignment = "low_rank_adapters[name] = adapters"
    assert code.count(assignment) == 1
    patched = code.replace(assignment, "low_rank_adapters[name] = {\"L\": l.cpu(), \"R\": r.cpu(), \"rank\": rank_svd}")
    scope = {}
    exec(compile(patched, "<7b-cmc-offload>", "exec"), vars(svd_utils), scope)
    svd_utils.modality_err_low_rank_decomposition = scope[solve.__name__]
    infer_quant.mas_quantize_model = mas_quantize_model
    cmc_path = work / "cmc.pt"
    mapping_path = work / "mapping.pt"

    def collect(llm, config, logger):
        model_live = llm.model.cuda().eval()
        mods = {name: m for name, m in model_live.named_modules() if isinstance(m, QuantLinear)}
        assert set(mods) == set(layout)
        assert sum(m.Lv is not None for m in mods.values()) == 168
        stats, handles = EnergyCollector(), []

        def register(name, module):
            calls = 0

            def reset(mod, arguments):
                nonlocal calls
                calls = 0

            def observe(quantizer, arguments):
                nonlocal calls
                phase = calls
                calls += 1
                if phase in (1, 2):
                    stats.update(name, "image" if phase == 1 else "text", arguments[0])

            def finish(mod, arguments, value):
                assert calls == 3

            handles.extend((module.register_forward_pre_hook(reset),
                            module.act_quantizer.register_forward_pre_hook(observe),
                            module.register_forward_hook(finish)))

        for name, module in mods.items():
            assert (module.out_features, module.in_features) == layout[name]
            assert module.weight_quantizer.n_bits == module.act_quantizer.n_bits == 4
            register(name, module)
        entries = torch.load(cache, map_location="cpu", weights_only=False)
        assert len(entries) == 128
        try:
            with torch.inference_mode():
                for i, item in enumerate(entries, 1):
                    model_live(**{name: value.cuda() for name, value in item.items() if torch.is_tensor(value)},
                               use_cache=False)
                    print("7B permutation calibration", i, len(entries), flush=True)
        finally:
            for h in handles:
                h.remove()
        mappings = stats.finalize([(n, m.in_features) for n, m in mods.items()])
        assert sum(x["image_samples"] == 0 for x in mappings.values()) == 28
        metadata = {"scale_sha256": hashlib.sha256(scales.read_bytes()).hexdigest(),
                    "scale_source": str(scales), "cmc": str(cmc_path), "calibration_cache": str(cache),
                    "definition": "Per-token normalized channel energy and per-sample mean, same A8-to-W4A4 procedure as 3B.",
                    "samples": 128, "seed": 2}
        partial = mapping_path.with_suffix(".partial")
        torch.save({"mappings": mappings, "metadata": metadata}, partial)
        partial.replace(mapping_path)

    author_main.evaluate = collect
    entry = author_dir / "infer_mas.py"
    sys.argv = [str(entry), "--model", str(model), "--net", "qwen2.5-vl-7b", "--mode", "infer",
                "--wbits", "4", "--abits", "4", "--quantize", "--LR", "--rank", ".2", "--quant_cmc", "0",
                "--n_cali_samples", "128", "--cali_data_type", "vision-audio-only", "--seed", "2",
                "--cache_dir", str(author_dir / "cache"), "--scales_path", str(scales),
                "--save_white_matrix_path", str(work / "white.pt"), "--save_low_rank_adapters", str(cmc_path),
                "--output_dir", str(work / "loader")]
    os.chdir(author_dir)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
