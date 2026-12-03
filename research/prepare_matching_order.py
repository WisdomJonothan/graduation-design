"""Collect modality channel ordering for an existing matching MAS checkpoint and CMC."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from qwen_vl_layout import projection_shapes, scale_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "model", "scales", "cmc", "cache", "trace-manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu-cap-mib", type=int, default=11500)
    args = parser.parse_args()
    root, work, model, scales, cmc, cache = [getattr(args, name).resolve() for name in
                                           ("root", "work", "model", "scales", "cmc", "cache")]
    assert all(path.is_file() for path in (scales, cmc, cache))
    assert not (work / "mapping.pt").exists()
    shapes = projection_shapes(json.loads((model / "config.json").read_text()))
    assert len(shapes) == 252
    trace = json.loads(args.trace_manifest.read_text())["trace_config"]
    assert Path(trace["model"]).resolve() == model and Path(trace["cache"]).resolve() == cache
    torch.set_num_threads(4)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_cap_mib * 2**20 / total))
    sys.path[:0] = [str(root), str(root / "author/masquant"), str(work.parent / "masquant-stream-infer-20261201")]
    os.environ.update(inference_mode="split_scales", HF_HUB_OFFLINE="1")
    import main as author
    from group_a4 import EnergyCollector
    from quantize.int_linear import QuantLinear
    from stream_mas import read_cmc

    scale_hash = hashlib.sha256(scales.read_bytes()).hexdigest()

    @torch.inference_mode()
    def collect(llm, _config, _logger):
        live = llm.model.cuda().eval()
        modules = {name: layer for name, layer in live.named_modules() if isinstance(layer, QuantLinear)}
        assert set(modules) == set(shapes)
        assert sum(layer.Lv is not None for layer in modules.values()) == 216
        stats, handles = EnergyCollector(), []

        def register(name, layer):
            calls = 0

            def reset(_layer, _arguments):
                nonlocal calls
                calls = 0

            def observe(_quantizer, arguments):
                nonlocal calls
                phase = calls
                calls += 1
                if phase in (1, 2):
                    stats.update(name, "image" if phase == 1 else "text", arguments[0])

            def finish(_layer, _arguments, _result):
                assert calls == 3

            handles.extend((layer.register_forward_pre_hook(reset), layer.act_quantizer.register_forward_pre_hook(observe),
                            layer.register_forward_hook(finish)))

        for name, layer in modules.items():
            assert (layer.out_features, layer.in_features) == shapes[name]
            register(name, layer)
        records = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
        assert len(records) == 128
        head = live.lm_head.register_forward_pre_hook(lambda _module, inputs: (inputs[0][:, -1:],))
        try:
            for index, record in enumerate(records, 1):
                live(**{key: value.cuda() for key, value in record.items() if torch.is_tensor(value)}, use_cache=False)
                print("Matching ordering calibration", index, 128, flush=True)
        finally:
            for handle in [head, *handles]:
                handle.remove()
        mappings = stats.finalize([(name, layer.in_features) for name, layer in modules.items()])
        assert sum(row["image_samples"] == 0 for row in mappings.values()) == 36
        metadata = {"scale_sha256": scale_hash, "scale_source": str(scales), "cmc": str(cmc),
                    "calibration_cache": str(cache), "samples": 128, "seed": 2,
                    "definition": "Same per-token normalized channel energy procedure as the original group64 study"}
        temporary = work / "mapping.partial"
        torch.save({"mappings": mappings, "metadata": metadata}, temporary)
        temporary.replace(work / "mapping.pt")
        folder = work / "fit-population"
        folder.mkdir(exist_ok=False)
        manifest = {"trace_config": trace, "scale_sha256": scale_hash,
                    "mapping_sha256": hashlib.sha256((work / "mapping.pt").read_bytes()).hexdigest(),
                    "scale_budget": scale_counts(shapes)[64], "methods": {},
                    "scope": "Group64 manifest for the separate equal-loss checkpoint, no adaptive width allocation"}
        (folder / "widths.json").write_text(json.dumps(manifest, indent=2))
        (work / "ordering-done.json").write_text(json.dumps({"projections": 252, "cmc_projections": 216,
                                                            "scale_sha256": scale_hash,
                                                            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}, indent=2))

    author.evaluate = collect
    source = root / "author/masquant/infer_mas.py"
    code = source.read_text()
    rewrites = {"from quantize.infer_quant import mas_quantize_model": "from stream_mas import mas_quantize_model",
                "torch.load(save_low_rank_adapters)": "read_cmc(save_low_rank_adapters)"}
    for old, replacement in rewrites.items():
        assert code.count(old) == 1
        code = code.replace(old, replacement)
    sys.argv = ["infer_mas.py", "--model", str(model), "--net", "qwen2.5-vl-3b", "--mode", "infer",
                "--wbits", "4", "--abits", "4", "--quantize", "--LR", "--rank", ".2", "--quant_cmc", "0",
                "--scales_path", str(scales), "--save_low_rank_adapters", str(cmc), "--output_dir", str(work / "loader")]
    os.chdir(source.parent)
    exec(compile(code, str(source), "exec"), {"__name__": "__main__", "__file__": str(source), "read_cmc": read_cmc})


if __name__ == "__main__":
    main()
