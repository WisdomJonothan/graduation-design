"""Build the author's matched vision whitening and CMC after verified 3B grouped A4 training."""

import argparse
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

from launch_train_contiguous64 import CACHE, CACHE_SHA, MODEL, STAGE, digest, read, require, write
from qwen_vl_layout import projection_shapes


VISION_CACHE = "dataloader_qwen2.5_vision-only_128.cache"
INFER_BYTES = {".05": 262545408, ".2": 1027104768}


def verify_training(stage, project):
    """Accept only the completed original-initialization 128×2 group64 training in this stage."""
    reg_path = stage / "training-registered.json"
    reg, done = read(reg_path), read(stage / "full-done.json")
    require(reg["project"] == str(project) and reg["resume"] is None and
            reg["weight_bits"] == reg["dynamic_activation_bits"] == 4 and
            reg["author_group_size_for_weights"] == 0 and reg["activation_group_width"] == 64 and
            reg["order"] == "contiguous, no sorting" and reg["vision_loss_coefficient"] == .5 and
            reg["layers"] == 36 and reg["optimizer_updates_per_layer_scheduled"] == 256 and
            reg["inputs_sha256"][str(project / "author/masquant/cache" / CACHE)] == CACHE_SHA,
            "Unexpected training configuration or calibration source")
    require(done["phase"] == "full" and done["verified"] is True and done["returncode"] == 0 and
            done["registration_sha256"] == digest(reg_path) and done["epoch_records"] == 72 and
            done["complete_layers"] == 36 and done["attempted_steps"] == done["actual_adamw_steps"] == 9216 and
            done["scheduled_minus_executed_adamw_steps"] == 0 and done["unstable_steps"] == [],
            "A verified 36-layer, 72-epoch-line, 9216-finite-update full run is required")
    attempt = Path(done["attempt"]).resolve()
    scales = Path(done["checkpoint"]).resolve()
    require(attempt.parent == stage / "attempts" and attempt.name.startswith("full-") and
            scales.parent.parent == attempt / "training" and scales.name == "mas_parameters.pth" and
            digest(scales) == done["checkpoint_sha256"], "Scale checkpoint outside the validated full run or changed")
    observed = read(attempt / "observations.json")
    fields = ("verified", "epoch_records", "complete_layers", "actual_adamw_steps", "attempted_steps",
              "unstable_steps", "registration_sha256", "checkpoint", "checkpoint_sha256")
    require(all(observed[k] == done[k] for k in fields), "Worker observations and final record differ")
    return done


def active_scales(checkpoint, shapes):
    """Report both signed modes exactly as stored, before launching the expensive teacher pass."""
    import torch

    values = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(set(values) == set(range(36)), "Unexpected calibration layer coverage")
    stats = {}
    for mode in ("text", "vision"):
        rows = []
        for name, (_, inputs) in shapes.items():
            if name.endswith(".down_proj"):
                continue
            _, _, _, layer, suffix = name.split(".", 4)
            raw = values[int(layer)][f"{suffix}.{mode}_smooth_scale"]
            require(raw.shape == (inputs,) and raw.dtype == torch.bfloat16, f"Wrong saved shape/dtype: {name}")
            v = raw.float()
            finite = v[torch.isfinite(v)]
            rows.append({"name": name, "elements": v.numel(), "nonfinite": v.numel() - finite.numel(),
                         "zeros": int((finite == 0).sum()), "negatives": int((finite < 0).sum()),
                         "nonzero_abs_le_1e-5": int(((finite.abs() <= 1e-5) & (finite != 0)).sum()),
                         "min_abs": float(finite.abs().min()) if finite.numel() else None})
        stats[mode] = {key: sum(r[key] for r in rows)
                       for key in ("elements", "nonfinite", "zeros", "negatives", "nonzero_abs_le_1e-5")}
        minima = [r["min_abs"] for r in rows if r["min_abs"] is not None]
        stats[mode].update(min_abs=min(minima, default=None), rows=rows)
    stats["down_projections"] = {"count": 36, "definition": "Author trans_scales supplies BF16 ones"}
    return stats


def validate_bank(bank, expected, kind):
    import torch

    require(set(bank) == set(expected), f"{kind} must cover exactly the 216 visual projections")
    nbytes = 0
    for name, (out, inp) in expected.items():
        if kind == "cmc":
            row = bank[name]
            rank = max(32, int(.2 * min(out, inp)))
            require(set(row) == {"L", "R", "rank"} and int(row["rank"]) == rank, f"Wrong CMC rank: {name}")
            tensors = ((row["L"], (inp, rank)), (row["R"], (rank, out)))
        else:
            require(kind == "white", "Unknown artifact type")
            tensors = ((bank[name], (inp, inp)),)
        for tensor, shape in tensors:
            require(tensor.device.type == "cpu" and tensor.dtype == torch.float64 and
                    tuple(tensor.shape) == shape and torch.isfinite(tensor).all().item(),
                    f"Nonfinite or incompatible {kind} on {name}")
            nbytes += tensor.numel() * tensor.element_size()
    return nbytes


def source_hashes(author, registration):
    keys = ("infer_mas.py", "models/LMClass.py", "models/modeling_qwen2_5_vl.py", "custom_dataset.py",
            "quantize/svd_utils.py", "quantize/quantizer.py", "quantize/int_linear.py")
    hashes = {key: digest(author / key) for key in keys}
    require(all(v == registration["source"]["author_files"][k] for k, v in hashes.items()),
            "Original inference/whitening source changed since group64 training registration")
    return hashes


def build(stage, project, attempt, full, shapes, spec):
    import torch

    author = project / "author/masquant"
    scales, white, cmc = Path(full["checkpoint"]), attempt / "white.pt", attempt / "cmc.pt"
    require(not white.exists() and not cmc.exists(), "Both white and CMC artifacts must start absent")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose only the leased GPU")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(author), str(project)]
    os.chdir(attempt)
    os.environ.update(HF_HOME=str(project / ".hf"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      inference_mode="split_scales")
    import main as author_main
    from quantize import svd_utils
    from quantize.int_linear import QuantLinear

    require(Path(author_main.__file__).resolve() == author / "main.py" and
            Path(svd_utils.__file__).resolve() == author / "quantize/svd_utils.py" and
            Path(inspect.getfile(QuantLinear)).resolve() == author / "quantize/int_linear.py",
            "Use the unmodified author loader, not the grouped training overlay")
    compensated = {k: v for k, v in shapes.items() if not k.endswith(".down_proj")}
    facts = {"teacher_image_tokens": []}
    get_white = svd_utils.get_white_matrix
    solve = svd_utils.modality_err_low_rank_decomposition
    # Keep the author's SVD, inverse, clamps, and FP64 factors. Only move finished factors to CPU.
    source = inspect.getsource(solve)
    target = "low_rank_adapters[name] = adapters"
    require(source.count(target) == 1, "Unexpected author CMC source")
    altered = source.replace(target, 'low_rank_adapters[name] = {"L": l.cpu(), "R": r.cpu(), "rank": rank_svd}')
    local = {}
    exec(compile(altered, "<offload-completed-group64-cmc>", "exec"), vars(svd_utils), local)
    solve_cpu = local[solve.__name__]

    def observed_white(model, processor, vision_scales, args, seq_len, data_type, output_type):
        require(data_type == "vision-only" and output_type == "vision" and args.n_cali_samples == 128 and
                args.batch_size == 1 and seq_len == 2048 and args.LR and not args.quantize and
                Path(args.cache_dir) / VISION_CACHE == Path(spec["vision_cache"]),
                "Unexpected whitening inputs")
        modules = dict(model.named_modules())
        require(all(isinstance(modules[k], torch.nn.Linear) and modules[k].weight.dtype == torch.bfloat16
                    and tuple(modules[k].weight.shape) == dims for k, dims in shapes.items()) and
                not any(isinstance(mod, QuantLinear) for mod in modules.values()) and not model.training,
                "Whitening requires the dense BF16 teacher before any MAS quantization")
        expected_hooks = {k for k, mod in modules.items() if isinstance(mod, torch.nn.Linear) and
                          not any(word in k for word in ("visual", "lm_head", "audio", "down"))}
        require(expected_hooks == set(compensated) and set(vision_scales) == set(shapes),
                "Wrong teacher/scale coverage")

        def observe(model, arguments, kwargs):
            image_tokens = int((kwargs["input_ids"] == model.config.image_token_id).sum())
            require(image_tokens > 0 and kwargs["input_ids"].shape[0] == 1, "Missing image in whiten cache")
            facts["teacher_image_tokens"].append(image_tokens)

        hook = model.register_forward_pre_hook(observe, with_kwargs=True)
        started = time.monotonic()
        try:
            bank = get_white(model, processor, vision_scales, args, seq_len, data_type, output_type)
        finally:
            hook.remove()
        require(len(facts["teacher_image_tokens"]) == 128, "Whitening did not use 128 native images")
        facts["white_seconds"] = time.monotonic() - started
        facts["white_tensor_bytes"] = validate_bank(bank, compensated, "white")
        return bank

    def observed_cmc(model, text_scales, vision_scales, white_bank, rank, weight_config, quant_cmc):
        require(rank == .2 and quant_cmc == 0 and weight_config["n_bits"] == 4 and
                weight_config["per_channel_axes"] == [0] and weight_config["group_size"] == 0 and
                weight_config["symmetric"] and weight_config["dynamic_method"] == "per_channel" and
                weight_config["lwc"] is False and weight_config["disable_zero_point"] is False and
                set(white_bank) == set(compensated) and "white_tensor_bytes" in facts,
                "Wrong CMC target, white source, or weight quantization")
        started = time.monotonic()
        bank = solve_cpu(model, text_scales, vision_scales, white_bank, rank, weight_config, quant_cmc)
        facts["cmc_seconds"] = time.monotonic() - started
        facts["cmc_tensor_bytes"] = validate_bank(bank, compensated, "cmc")
        require(facts["cmc_tensor_bytes"] == INFER_BYTES[".2"] * 4, "Incorrect FP64 mother-bank size")
        return bank

    svd_utils.get_white_matrix = observed_white
    svd_utils.modality_err_low_rank_decomposition = observed_cmc
    # infer_mas calls evaluate unconditionally. This build has no --quantize and no scoring.
    def finish(llm, args, logger):
        require(not args.quantize and white.is_file() and cmc.is_file() and "cmc_tensor_bytes" in facts,
                "Both newly rebuilt banks are required")

    author_main.evaluate = finish
    entry = author / "infer_mas.py"
    sys.argv = [str(entry), "--model", str(project / "models" / MODEL), "--net", "qwen2.5-vl-3b",
                "--mode", "infer", "--wbits", "4", "--abits", "4", "--LR", "--rank", ".2", "--quant_cmc", "0",
                "--seed", "2", "--n_cali_samples", "128", "--cali_data_type", "vision-audio-only",
                "--cache_dir", str(author / "cache"),
                "--scales_path", str(scales), "--output_dir", str(attempt / "loader"),
                "--save_white_matrix_path", str(white), "--save_low_rank_adapters", str(cmc)]
    spec["author_argv"] = list(sys.argv)
    write(attempt / "build-inputs.json", spec)
    started = time.monotonic()
    runpy.run_path(str(entry), run_name="__main__")
    require(digest(scales) == full["checkpoint_sha256"] and digest(Path(spec["vision_cache"])) == spec["vision_cache_sha256"],
            "Inputs changed during the build")
    record = {**spec, **facts, "verified": True, "white": str(white), "white_sha256": digest(white),
              "white_archive_bytes": white.stat().st_size, "cmc": str(cmc), "cmc_sha256": digest(cmc),
              "cmc_archive_bytes": cmc.stat().st_size, "total_seconds": time.monotonic() - started,
              "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    write(attempt / "verified.json", record)
    write(stage / "contiguous64-cmc-done.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true", help="CPU validation only")
    action.add_argument("--build", action="store_true", help="Take the selected clear GPU's common lease and build once")
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--stage", type=Path, default=STAGE)
    args = parser.parse_args()
    stage, project = args.stage.resolve(), args.root.resolve()
    full = verify_training(stage, project)
    reg = read(stage / "training-registered.json")
    model = project / "models" / MODEL
    author = project / "author/masquant"
    for src, expected in reg["inputs_sha256"].items():
        path = Path(src)
        if path.parent == model:
            require(digest(path) == expected, f"Dense teacher weights/config differ from training: {path}")
    shapes = projection_shapes(read(model / "config.json"))
    require(len(shapes) == 252, "Expected 3B projection layout")
    cache = author / "cache" / VISION_CACHE
    require(cache.is_file(), "Original vision-only 128 cache required; author fallback must never run")
    scales = Path(full["checkpoint"])
    stats = active_scales(scales, shapes)
    short = {m: {k: v for k, v in stats[m].items() if k != "rows"} for m in ("text", "vision")}
    print(json.dumps({"active_scale_stats": short}), flush=True)
    stats_path = stage / f"cmc-active-scale-{full['checkpoint_sha256']}.json"
    audit = {"checkpoint": str(scales), "checkpoint_sha256": digest(scales), "statistics": stats}
    if stats_path.exists():
        require(read(stats_path) == audit, "Previously recorded scale checks differ")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=stage, suffix=".tmp", delete=False,
                                         encoding="utf-8") as tmp:
            json.dump(audit, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(stats_path)
    require(all(s["zeros"] == s["nonfinite"] == 0 for s in short.values()),
            f"Zero or nonfinite active scales. See {stats_path}")
    spec = {"scope": "Fresh author FP64 vision-only whitening and unquantized CMC factors after native A4 contiguous64 training.",
            "initialization": "Original BF16 128 text-vision raw activation statistics; no learned A8 scales or warm start.",
            "training_registration_sha256": full["registration_sha256"], "training_done_sha256": digest(stage / "full-done.json"),
            "scales": str(scales), "scales_sha256": full["checkpoint_sha256"], "active_scale_audit": str(stats_path),
            "vision_cache": str(cache), "vision_cache_sha256": digest(cache), "mother_rank_ratio": .2,
            "quant_cmc": 0, "author_source_sha256": source_hashes(author, reg),
            "build_wrapper_sha256": digest(Path(__file__)), "runtime_bf16_cmc_bytes": INFER_BYTES,
            "teacher": "Dense BF16 before QuantLinear conversion; original image-mask Gram of X/S_v; author FP64 SVD.",
            "quantize_state_in_cmc": "Only author W4 per-output quantizer on S_t W in the residual; no activation quantizer.",
            "projection_count": 252, "visual_cmc_count": 216}
    if args.check_only:
        print(json.dumps(spec, indent=2), flush=True)
        return
    require(args.gpu is not None, "--build requires the explicitly selected physical --gpu")
    import fcntl

    common = stage.parent / "masquant-full-groups-20261201" / f"gpu-{args.gpu}.lock"
    with (stage / "contiguous64-cmc.lock").open("a") as controller, common.open("a") as lease:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done_path = stage / "contiguous64-cmc-done.json"
        if done_path.exists():
            prior = read(done_path)
            require(prior["verified"] and all(prior[k] == v for k, v in spec.items()) and
                    all(digest(Path(prior[k])) == prior[k + "_sha256"] for k in ("cmc", "white")),
                    "Existing verification differs; original preserved")
            print(done_path, flush=True)
            return
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pids = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        require(not pids, f"GPU {args.gpu} has compute clients; use a clear GPU")
        existing = os.environ.get("CUDA_VISIBLE_DEVICES")
        require(existing in (None, "", str(args.gpu)), "Visible GPU and requested physical lease differ")
        # active_scales used CPU tensors only. Set visibility before torch's first CUDA access.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        payload = sum(8 * inp**2 for key, (_, inp) in shapes.items() if not key.endswith(".down_proj"))
        payload += INFER_BYTES[".2"] * 4
        require(shutil.disk_usage(stage).free > payload + 64 * 2**20, "Insufficient space for both FP64 banks")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = stage / "cmc-attempts" / stamp
        attempt.mkdir(parents=True, exist_ok=False)
        spec.update(gpu=args.gpu, expected_raw_artifact_bytes=payload)
        write(attempt / "build-inputs.json", spec)
        try:
            build(stage, project, attempt, full, shapes, spec)
        except BaseException as error:
            write(attempt / "failure.json", {"type": type(error).__name__, "detail": str(error)})
            raise
        print(done_path, flush=True)


if __name__ == "__main__":
    main()
