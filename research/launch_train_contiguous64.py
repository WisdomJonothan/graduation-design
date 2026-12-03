"""Train MAS scales from the 3B author initialization with contiguous-64 A4 inputs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


STAGE = Path("/homeB/wujiaheng/masquant-train-group64-20261203")
MODEL = "Qwen2.5-VL-3B-Instruct"
CACHE = f"dataloader_{MODEL}_text-vision_128.cache"
CACHE_SHA = "ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e"
AUTHOR_MAIN = "fa1dbad3ea740377628013b3771bf96fab08b9cc3bf371cfc30920cf61daad76"
AUTHOR_MAS = "386371217c24fb2d77090306a5ba9c15a573219ed4258c5fb77661f705abe075"
CAP_MIB = 8192
SMOKE_STEPS = 4
HERE = Path(__file__).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def author_args(project, output):
    return [
        "--model",
        str(project / "models" / MODEL),
        "--mode",
        "train",
        "--epochs",
        "2",
        "--wbits",
        "4",
        "--abits",
        "4",
        "--let",
        "--loss_multi_modal_mae_alpha",
        "--dataset-type",
        "text-vision",
        "--nsamples",
        "128",
        "--seed",
        "2",
        "--batch_size",
        "1",
        "--let_lr",
        "0.05",
        "--symmetric",
        "--group_size",
        "0",
        "--act-scales",
        str(project / "results/w4a8-work" / f"{MODEL}-text-vision-128.pt"),
        "--output_dir",
        str(output),
    ]


def prepare(stage, project):
    from prepare_contiguous64_overlay import build_overlay

    author = project / "author/masquant"
    model = project / "models" / MODEL
    cache = author / "cache" / CACHE
    stats = project / "results/w4a8-work" / f"{MODEL}-text-vision-128.pt"
    require(
        all(
            p.is_file()
            for p in (cache, stats, model / "config.json", project / ".venv-fa312/bin/python")
        ),
        "Missing 3B model, original input statistics/cache, or project Python",
    )
    require(digest(cache) == CACHE_SHA, "Calibration cache differs from the frozen 128 examples")
    require(
        digest(author / "main.py") == AUTHOR_MAIN
        and digest(author / "quantize/masquant.py") == AUTHOR_MAS,
        "Base training source differs from the verified original vision-loss 0.5 run",
    )
    overlay = stage / "source"
    result = build_overlay(author, overlay)
    require(
        digest(overlay / "main.py") == AUTHOR_MAIN
        and digest(overlay / "quantize/masquant.py") == AUTHOR_MAS,
        "The overlay changed the author's trainer or loss",
    )
    # main.py uses ./cache relative to its working directory. Only link the verified input;
    # otherwise the upstream fallback would select/generate and write another calibration set.
    cwd = stage / "runtime"
    (cwd / "cache").mkdir(parents=True, exist_ok=True)
    link = cwd / "cache" / CACHE
    if not link.exists() and not link.is_symlink():
        link.symlink_to(cache)
    require(link.is_symlink() and link.resolve() == cache.resolve(), "Isolated cache link is incorrect")
    index = model / "model.safetensors.index.json"
    shards = sorted(set(read(index)["weight_map"].values()))
    require(shards and all((model / name).is_file() for name in shards), "Base weight shards incomplete")
    # The shape index+shard identities are frozen for the smoke/full pair.
    sources = {
        str(p): digest(p)
        for p in (
            model / "config.json",
            index,
            stats,
            HERE,
            HERE.with_name("prepare_contiguous64_overlay.py"),
        )
    }
    sources.update({str(model / name): digest(model / name) for name in shards})
    sources[str(cache)] = CACHE_SHA
    frozen = {
        "scope": "Only MAS training. The smoke runs four first-layer AdamW updates on the same full cache.",
        "inputs_sha256": sources,
        "source": result,
        "project": str(project),
        "cwd": str(cwd),
        "author_arguments": author_args(project, Path("{fresh_attempt}") / "training"),
        "resume": None,
        "weight_bits": 4,
        "author_group_size_for_weights": 0,
        "dynamic_activation_bits": 4,
        "activation_group_width": 64,
        "order": "contiguous, no sorting",
        "vision_loss_coefficient": 0.5,
        "optimizer_updates_per_layer_scheduled": 256,
        "layers": 36,
        "smoke_updates": SMOKE_STEPS,
        "torch_allocator_cap_mib": CAP_MIB,
        "inference_mode": "split_scales",
    }
    path = stage / "training-registered.json"
    if path.exists():
        require(
            read(path) == json.loads(json.dumps(frozen)),
            "Prepared inputs/code changed; use a separate stage",
        )
    else:
        write(path, frozen)
    return path


class FinishedSmoke(Exception):
    """The fourth real optimizer step has just completed."""


def record_training(torch, int_linear, scaler_class, smoke):
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    counts, group_rows, steps = Counter(), Counter(), []
    original = int_linear.quantize_activation

    def observed(quantizer, modality, value, *, group_width=64):
        require(group_width == 64, "Unexpected activation group width")
        result = original(quantizer, modality, value, group_width=group_width)
        if quantizer.n_bits == 4 and quantizer.enable:
            # In text/vision calibration empty/masked audio does not imply active audio tokens.
            require(value.shape[-1] % 64 == 0, "A4 dimension not divisible by 64")
            counts[modality] += 1
            group_rows[modality] += value.numel() // 64
        return result

    int_linear.quantize_activation = observed
    steps_done = [0]
    before = {}

    def pre_step(optimizer, args, kwargs):
        if isinstance(optimizer, torch.optim.AdamW):
            before.clear()
            before.update(
                {
                    id(p): p.detach().clone()
                    for group in optimizer.param_groups
                    for p in group["params"]
                    if p.grad is not None
                }
            )

    handles = [register_optimizer_step_pre_hook(pre_step)] if smoke else []

    def hook(optimizer, args, kwargs):
        if not isinstance(optimizer, torch.optim.AdamW):
            return
        steps_done[0] += 1
        if smoke:
            with torch.no_grad():
                active = [
                    p for group in optimizer.param_groups for p in group["params"] if p.grad is not None
                ]
                require(
                    active
                    and all(torch.isfinite(p).all() and torch.isfinite(p.grad).all() for p in active),
                    "Nonfinite or missing MAS parameters/gradients",
                )
                norm = sum(float(p.grad.float().square().sum()) for p in active)
                changed = sum(int((p != before[id(p)]).sum().item()) for p in active)
                require(math.isfinite(norm), "Nonfinite gradient norm")
                steps.append(
                    {
                        "step": steps_done[0],
                        "gradient_squared_norm": norm,
                        "active_tensors": len(active),
                        "changed_parameter_elements": changed,
                    }
                )

    handles.append(register_optimizer_step_post_hook(hook))
    original_scaler = scaler_class.__call__
    tried = {"attempts": 0, "unstable": []}

    def scaler(self, loss, optimizer, *args, **kwargs):
        index = tried["attempts"]
        tried["attempts"] += 1
        prior = steps_done[0]
        result = original_scaler(self, loss, optimizer, *args, **kwargs)
        if steps_done[0] != prior + 1 or result is None or not math.isfinite(float(result)):
            tried["unstable"].append(
                {
                    "attempt": index + 1,
                    "layer": index // 256,
                    "epoch": index % 256 // 128,
                    "sample": index % 128,
                    "executed": steps_done[0] == prior + 1,
                    "norm": str(result),
                    "loss": str(float(loss.detach())),
                }
            )
            require(
                not smoke, f"Original optimizer skipped or returned invalid norm on smoke sample {index}"
            )
        if smoke and tried["attempts"] == SMOKE_STEPS:
            require(
                steps_done[0] == SMOKE_STEPS and not tried["unstable"],
                "Smoke requires four consecutive finite updates",
            )
            require(
                any(
                    row["gradient_squared_norm"] > 0 and row["changed_parameter_elements"] > 0
                    for row in steps
                ),
                "No finite nonzero parameter update in smoke",
            )
            raise FinishedSmoke()
        return result

    scaler_class.__call__ = scaler

    def restore():
        scaler_class.__call__ = original_scaler
        int_linear.quantize_activation = original
        for handle in handles:
            handle.remove()

    return counts, group_rows, steps_done, steps, tried, restore


def validate_full(attempt, torch):
    logs = list((attempt / "training").glob("*/log_rank*.txt"))
    paths = list((attempt / "training").glob("*/mas_parameters.pth"))
    require(
        len(logs) == len(paths) == 1 and logs[0].parent == paths[0].parent,
        "Missing unique full-scale output",
    )
    log = logs[0].read_text(encoding="utf8")
    entries = re.findall(r"layer (\d+) iter (\d+) loss:(\S+) norm:(\S+) max memory_allocated (\S+)", log)
    require(
        len(entries) == 72
        and {(int(i), int(e)) for i, e, *_ in entries} == {(i, e) for i in range(36) for e in range(2)},
        "Incomplete 36×2 MAS epoch records",
    )
    require(
        all(math.isfinite(float(v)) for entry in entries for v in entry[2:]), "Nonfinite epoch metric"
    )
    scales = torch.load(paths[0], weights_only=True, map_location="cpu")
    require(
        set(scales) == set(range(36))
        and all(
            params and all(torch.isfinite(v).all() for v in params.values())
            for params in scales.values()
        ),
        "Nonfinite or incomplete scale checkpoint",
    )
    return {
        "checkpoint": str(paths[0]),
        "checkpoint_sha256": digest(paths[0]),
        "complete_layers": 36,
        "epoch_records": 72,
        "original_log": str(logs[0]),
        "author_log_peak_allocated_mib": max(float(e[-1]) for e in entries),
    }


def train(stage, project, phase, attempt):
    import torch
    import pdb

    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Scheduler must expose exactly one CUDA GPU using CUDA_VISIBLE_DEVICES",
    )
    device = torch.cuda.get_device_properties(0)
    require(device.total_memory >= CAP_MIB * 2**20, "Assigned GPU is smaller than allocator cap")
    torch.cuda.set_per_process_memory_fraction(CAP_MIB * 2**20 / device.total_memory, 0)
    overlay = stage / "source"
    sys.path.insert(0, str(overlay))
    import main as author
    import importlib

    int_linear = importlib.import_module("quantize.int_linear")
    masquant = importlib.import_module("quantize.masquant")
    require(
        Path(author.__file__).resolve() == overlay / "main.py"
        and Path(masquant.__file__).resolve() == overlay / "quantize/masquant.py"
        and Path(int_linear.__file__).resolve() == overlay / "quantize/int_linear.py"
        and int_linear.quantize_activation.__module__ == "quantize.mas_contiguous64_activation",
        "Imported modules do not match the contiguous-64 overlay",
    )
    require(
        Path.cwd() == stage / "runtime"
        and Path("cache", CACHE).resolve() == (project / "author/masquant/cache" / CACHE).resolve(),
        "Wrong author cache or working directory",
    )

    def fail_debug(*args, **kwargs):
        raise FloatingPointError("Original MAS numerical diagnostic entered pdb")

    pdb.set_trace = fail_debug
    require(phase in ("smoke", "full"), "Unknown training phase")
    smoke = phase == "smoke"
    argv = author_args(project, attempt / "training")
    counts, group_rows, done_steps, history, tried, restore = record_training(
        torch, int_linear, masquant.utils.FlexibleScaler, smoke
    )
    stats = {
        "phase": phase,
        "args": argv,
        "gpu": device.name,
        "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "allocator_limit_mib": CAP_MIB,
        "torch_cuda": torch.version.cuda,
        "python": sys.version,
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "torchvision", "transformers", "flash-attn")
        },
        "registration_sha256": digest(stage / "training-registered.json"),
    }
    start = time.monotonic()
    try:
        try:
            author.main_entry(argv)
        except FinishedSmoke:
            require(smoke and done_steps[0] == SMOKE_STEPS, "Unexpected early stop")
        else:
            require(not smoke, "Smoke returned without four real optimizer steps")
        require(
            all(counts[k] and group_rows[k] for k in ("text", "vision", "audio")),
            "Expected the original text, vision and masked-zero audio calls",
        )
        if smoke:
            require(
                not list((attempt / "training").glob("*/mas_parameters.pth")),
                "Smoke must not produce a checkpoint",
            )
        else:
            require(0 < done_steps[0] <= 9216, "Invalid number of actual AdamW steps")
            stats.update(validate_full(attempt, torch))
            stats["scheduled_minus_executed_adamw_steps"] = 9216 - done_steps[0]
            if tried["attempts"] != 9216 or done_steps[0] != 9216 or tried["unstable"]:
                stats.update(verified=False, status="numerically_unstable_or_incomplete")
                raise RuntimeError(
                    "Checkpoint preserved; not all 9216 scheduled updates completed with finite norms"
                )
        stats["verified"] = True
    finally:
        restore()
        stats.setdefault("verified", False)
        stats.update(
            elapsed_training_seconds=time.monotonic() - start,
            quantizer_calls=dict(counts),
            quantizer_group_rows_including_masked=dict(group_rows),
            actual_adamw_steps=done_steps[0],
            attempted_steps=tried["attempts"],
            unstable_steps=tried["unstable"],
            smoke_gradients=history,
            peak_torch_allocated_mib=torch.cuda.max_memory_allocated(0) / 2**20,
            peak_torch_reserved_mib=torch.cuda.max_memory_reserved(0) / 2**20,
        )
        write(attempt / "observations.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--project", type=Path, default=Path.home() / "masquant-repro")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--worker-attempt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    stage, project = args.stage.resolve(), args.project.resolve()
    if args.worker_attempt:
        require(
            args.worker_attempt.resolve().parent == stage / "attempts" and args.phase,
            "Invalid worker attempt",
        )
        train(stage, project, args.phase, args.worker_attempt.resolve())
        return
    import fcntl

    require(
        stage != project and stage not in project.parents and project not in stage.parents,
        "Use a standalone stage outside the original project",
    )
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / "launcher.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare(stage, project)
        if args.prepare_only:
            print(manifest, flush=True)
            return
        sha = digest(manifest)
        complete = stage / f"{args.phase}-done.json"
        if complete.exists():
            require(
                read(complete)["registration_sha256"] == sha, "Completion record has different inputs"
            )
            if args.phase == "full":
                previous = read(complete)
                require(
                    digest(Path(previous["checkpoint"])) == previous["checkpoint_sha256"],
                    "Completed checkpoint changed",
                )
            print(complete, flush=True)
            return
        if args.phase == "full":
            prior = read(stage / "smoke-done.json")
            require(
                prior["verified"]
                and prior["returncode"] == 0
                and prior["actual_adamw_steps"] == SMOKE_STEPS
                and prior["registration_sha256"] == sha,
                "Verified first-layer smoke required before full training",
            )
        (stage / "attempts").mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = stage / "attempts" / f"{args.phase}-{stamp}"
        attempt.mkdir()
        cmd = [
            str(project / ".venv-fa312/bin/python"),
            "-u",
            str(HERE),
            "--stage",
            str(stage),
            "--project",
            str(project),
            "--phase",
            args.phase,
            "--worker-attempt",
            str(attempt),
        ]
        env = {
            **os.environ,
            "HF_HOME": str(project / ".hf"),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "inference_mode": "split_scales",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": os.pathsep.join([str(stage / "source"), str(project)]),
        }
        require(bool(env.get("CUDA_VISIBLE_DEVICES")), "Set the scheduler-assigned CUDA_VISIBLE_DEVICES")
        start = time.monotonic()
        with (attempt / "train.log").open("x") as log:
            status = subprocess.run(
                cmd,
                env=env,
                cwd=stage / "runtime",
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(controller.fileno(),),
            ).returncode
        process = {
            "registration_sha256": sha,
            "phase": args.phase,
            "attempt": str(attempt),
            "log": str(attempt / "train.log"),
            "returncode": status,
            "elapsed_process_seconds": time.monotonic() - start,
            "command": cmd,
        }
        write(attempt / "process.json", process)
        if status:
            raise SystemExit(status if status > 0 else 128 - status)
        observed = read(attempt / "observations.json")
        require(
            observed.get("verified") and observed["registration_sha256"] == sha,
            "The worker did not verify its outputs",
        )
        write(complete, {**observed, **process})
        print(complete, flush=True)


if __name__ == "__main__":
    main()
