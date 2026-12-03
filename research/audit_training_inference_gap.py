"""CPU local reconstruction of the MAS training and shared-weight CMC inference graphs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from fit_widths import active_scales, checkpoint_scales, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes


NAMES = tuple(f"model.language_model.layers.{layer}.{suffix}" for layer in (4, 16, 30)
              for suffix in ("self_attn.q_proj", "mlp.gate_proj"))
EPS = 1e-5


def stamp(path):
    st = path.stat()
    return {"path": str(path.resolve()), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def update_digest(digest, value):
    digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())


def read_image_rows(directory, capture, shapes):
    # Each record temporarily mmaps all projection storages. Copy only the six selected slices.
    samples = {name: [] for name in NAMES}
    counts = []
    digest = hashlib.sha256()
    for i in range(128):
        trace = torch.load(directory / f"sample-{i:03}.pt", map_location="cpu", mmap=True, weights_only=True)
        image, text = trace["image_positions"], trace["text_positions"]
        positions = torch.cat((image, text))
        ni = len(image)
        if (trace["index"] != i or ni == 0 or ni > capture["positions_per_modality"] or
                len(text) == 0 or len(positions.unique()) != len(positions) or
                positions.min() < 0 or positions.max() >= trace["tokens"]):
            raise ValueError(f"Invalid selected positions in trace {i}")
        counts.append(ni)
        digest.update(f"{i}/{ni}/".encode())
        update_digest(digest, image)
        for name in NAMES:
            x = trace["features"][name]
            if x.dtype != torch.bfloat16 or x.shape != (len(positions), shapes[name][1]):
                raise ValueError(f"Unexpected projection input {i} {name}")
            v = x[:ni].clone()
            if not torch.isfinite(v).all():
                raise ValueError(f"Nonfinite BF16 image row {i} {name}")
            update_digest(digest, v)
            samples[name].append(v)
    return {name: torch.cat(rows) for name, rows in samples.items()}, counts, digest.hexdigest()


def norm2(x):
    return float(x.square().sum(dtype=torch.float64))


def norm1(x):
    return float(x.abs().sum(dtype=torch.float64))


class Stats:
    """All component norms and graph differences have the same clean target denominator."""

    def __init__(self):
        self.values = {}
        self.signed_cross = 0.
        self.cells = 0

    def add(self, name, residual):
        vals = self.values.setdefault(name, [0., 0.])
        vals[0] += norm2(residual)
        vals[1] += norm1(residual)

    def finish(self):
        e, a = self.values["clean_reference"]
        if min(e, a) <= 0:
            raise ValueError("Zero clean output norm")
        result = {}
        for key, (s2, s1) in self.values.items():
            if not math.isfinite(s2) or not math.isfinite(s1):
                raise ValueError(f"Nonfinite measured norm {key}")
            result[key] = {"l2": math.sqrt(s2), "relative_l2": math.sqrt(s2/e),
                           "relative_mse": s2/e, "relative_mae": s1/a}
        a2 = self.values["visual_weight_quant_term"][0]
        b2 = self.values["activation_coupling_term"][0]
        # FP32 projection outputs are evaluated separately, so the algebraic identity
        # has ordinary GEMM rounding. The residual is numerically checked, not set to 0.
        identity_rel = math.sqrt(self.values["identity_residual"][0]) / (
            math.sqrt(e) + math.sqrt(a2) + math.sqrt(b2))
        # Preserve even a numerically ill-conditioned cell so its raw residual can be examined.
        identity_ok = identity_rel <= 5e-5
        if not identity_ok:
            print(f"Identity needs numerical review: relative residual {identity_rel:g}", flush=True)
        return {
            "cells": self.cells, "clean_sum_sq": e, "clean_sum_abs": a,
            "metrics": result,
            "two_terms_cross_2dot_over_clean_sq": 2*self.signed_cross/e,
            "two_terms_cosine": self.signed_cross/math.sqrt(a2*b2) if a2*b2 else None,
            "identity_l2_over_clean_plus_term_norms": identity_rel, "identity_within_5e-5": identity_ok,
        }


def checked_quant(q, x, bits):
    y = q(x)
    if (q.n_bits != bits or q.group_size is not None or not q.symmetric or
            q.scale.shape != (x.shape[0], 1) or q.scale.dtype != torch.bfloat16 or
            y.dtype != torch.bfloat16):
        raise RuntimeError(f"Expected BF16 dynamic row scales at {bits} bits")
    return y


def replay(x, weight, ref, st, sv, factors, act, quant_w, chunk_size):
    eps = sv.new_tensor(EPS)
    if not torch.isfinite(st).all() or not torch.isfinite(sv).all() or (
            (st == 0).any() or (sv == 0).any() or ((sv+eps) == 0).any()):
        raise ValueError("Invalid smoothing divisor")
    n, k = weight.shape
    rank = max(32, int(min(n, k)*.2))
    if (st.shape != (k,) or sv.shape != (k,) or weight.dtype != torch.bfloat16 or
            tuple(factors["L"].shape) != (k, rank) or tuple(factors["R"].shape) != (rank, n)
            or int(factors["rank"]) != rank):
        raise ValueError("Smoothing factors or CMC bank do not match projection and rank ratio .2")
    # Match infer_quant.py's storage precision, then accumulate all diagnostic GEMMs in FP32.
    left, right = (factors[key].bfloat16().float() for key in ("L", "R"))
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Nonfinite runtime adapter")
    wv = weight*sv
    qt = checked_quant(quant_w, weight*st, 4)
    qv = checked_quant(quant_w, wv, 4).float()
    # svd_utils.py subtracts in the source dtype BEFORE promoting its SVD input to FP64.
    author_delta = (wv-qt).float()
    qt = qt.float()
    ideal_delta = wv.float()-qt
    visual_loss_w = wv.float()-qv
    calls = {4: Stats(), 8: Stats()}
    for start in range(0, len(x), chunk_size):
        xx = x[start:start+chunk_size]
        target = ref[start:start+chunk_size]
        z = xx/sv
        z_train = xx/(sv+eps)
        zf = z.float()
        full = F.linear(zf, ideal_delta)
        authored_full = F.linear(zf, author_delta)
        deployed_rank = (zf @ left) @ right
        for bits, stats in calls.items():
            act.change_n_bits(bits)
            qz = checked_quant(act, z, bits).float()
            main = F.linear(qz, qt)
            y_train = F.linear(qz, qv)
            y_actual = y_train if torch.equal(z, z_train) else F.linear(
                checked_quant(act, z_train, bits).float(), qv)
            y_full, y_author, y_trunc = main+full, main+authored_full, main+deployed_rank
            weight_term = F.linear(qz, visual_loss_w)
            coupling = F.linear(zf-qz, ideal_delta)
            gap = y_full-y_train
            stats.cells += target.numel()
            stats.add("clean_reference", target)
            for label, y in (("y_train_noeps", y_train), ("y_train_actual", y_actual),
                             ("y_inf_full", y_full), ("y_inf_full_author_delta", y_author),
                             ("y_inf_trunc", y_trunc)):
                stats.add(label, y-target)
            for label, err in (("full_minus_train_noeps", gap), ("trunc_minus_train_actual", y_trunc-y_actual),
                               ("training_epsilon_change", y_actual-y_train),
                               ("full_delta_bf16_rounding_change", y_author-y_full),
                               ("rank02_vs_author_dense_target", y_trunc-y_author),
                               ("visual_weight_quant_term", weight_term),
                               ("activation_coupling_term", coupling),
                               ("identity_residual", gap-(weight_term+coupling))):
                stats.add(label, err)
            stats.signed_cross += float((coupling*weight_term).sum(dtype=torch.float64))
    return {"rank": rank, "epsilon_as_bf16": float(eps),
            "scale_channels_changed_by_epsilon": int(((sv+eps) != sv).sum()),
            "activation_bits": {str(bits): stats.finish() for bits, stats in calls.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Incremental JSON. Same protocol can resume.")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--chunk", type=int, default=128, help="Maximum image rows per GEMM batch")
    args = parser.parse_args()
    if args.threads < 1 or args.chunk < 1:
        parser.error("Expected positive --threads and --chunk")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    _, act, quant_w = setup(args.root)
    manifest = args.traces/"capture.json"
    capture = json.loads(manifest.read_text())
    shapes = projection_shapes(capture["model_config"])
    if (capture["samples"] != 128 or capture["dtype"] != "bfloat16" or
            len(shapes) != 252 or any(n not in capture["projections"] for n in NAMES)):
        raise ValueError("Expected the 128-prompt, clean BF16 Qwen2.5-VL-3B trace archive")
    model = Path(capture["model"])
    index_path = model/"model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"]
    x, counts, inputs_sha = read_image_rows(args.traces, capture, shapes)
    print(f"Loaded {sum(counts)} selected image tokens across 128 traces", flush=True)
    runs, sources = {}, {}
    for bits in (4, 8):
        path, scales = checkpoint_scales(args.root, bits)
        cp = args.root/f"results/w4a{bits}-work/cmc-rank02.pt"
        bank = torch.load(cp, map_location="cpu", mmap=True, weights_only=True)["vision"]
        runs[bits] = (scales, bank)
        sources[str(bits)] = {"smoothing": stamp(path), "smooth_sha256": sha256(path), "cmc": stamp(cp)}
    protocol = {"source_sha256": sha256(Path(__file__)), "sources": sources, "names": list(NAMES),
                "author_sources": {name: sha256(args.root/"author/masquant/quantize"/name) for name in
                                   ("quantizer.py", "int_linear.py", "svd_utils.py", "infer_quant.py")},
                "fit_widths_sha256": sha256(Path(__file__).with_name("fit_widths.py")),
                "model_index_sha256": sha256(index_path), "model": str(model),
                "trace_sha256": sha256(manifest), "selected_inputs_sha256": inputs_sha,
                "image_counts_per_prompt": counts, "cpu_threads": args.threads, "chunk": args.chunk,
                "torch": str(torch.__version__), "device": "cpu"}
    description = {
        "scope": "Selected image tokens of 128 clean BF16 calibration prompts, six bias-free linear terms. "
                 "Clean inputs held fixed across graphs. Diagnostic projection error only.",
        "arithmetic": "Scale multiplication/division, W4 and global per-token A4/A8 fake quantization, "
                      "epsilon and runtime adapter storage use BF16. F.linear, rank matmuls and output "
                      "addition use FP32. This measures the graphs with standardized FP32 arithmetic.",
        "reference": "y_fp = linear(x,W) without shared bias. y_train_actual uses BF16(sv+BF16(1e-5)); "
                     "y_train_noeps and inference use z=BF16(x/sv). Qt=Q4(BF16(W*st)), "
                     "Wv=BF16(W*sv), Qv=Q4(Wv). All W arrays [out,in].",
        "paths": "train = linear(Qa(z),Qv); ideal full = linear(Qa(z),Qt)+linear(z,Wv-Qt). "
                 "The author dense target casts the BF16 weight difference to FP32. "
                 "Trunc uses the corresponding stored vision L[in,r], R[r,out], quant_cmc=0.",
        "decomposition": "ideal_full - train_noeps = linear(Qa(z),Wv-Qv) + linear(z-Qa(z),Wv-Qt). "
                         "The two signed vector terms can cancel. Cross term measures their interaction.",
        "metrics": "For output rows, relative MSE=sum((y-y_fp)^2)/sum(y_fp^2), "
                   "relative MAE=sum(abs(y-y_fp))/sum(abs(y_fp)). For difference/component rows, "
                   "the same denominators normalize the named difference. clean_reference reports "
                   "target energy normalized to itself. Projection summaries use equal-projection medians.",
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        report = json.loads(out.read_text())
        if report["protocol"] != protocol or list(report["projections"]) != list(NAMES[:len(report["projections"])]):
            raise ValueError("Existing output uses a different protocol or projection order")
    else:
        report = {"protocol": protocol, "description": description, "complete": False, "projections": {}}
    for i, name in enumerate(NAMES, 1):
        if name in report["projections"]:
            continue
        w = load_weight(model, index, name, "cpu")
        if w.shape != shapes[name]:
            raise ValueError(f"Wrong shape for {name}")
        ref = F.linear(x[name].float(), w.float())
        row = {"shape_out_in": list(w.shape), "n_image_rows": len(ref), "calibration": {}}
        print(f"[{i}/6] {name} start", flush=True)
        for bits, (scales, bank) in runs.items():
            st, sv = active_scales(scales, name, w)
            row["calibration"][str(bits)] = replay(x[name], w, ref, st, sv, bank[name], act, quant_w, args.chunk)
        report["projections"][name] = row
        write_json(out, report)
        print(f"[{i}/6] {name} saved", flush=True)
    report["median_relative_mse"] = {
        f"cal{cb}_act{ab}": {key: median(p["calibration"][cb]["activation_bits"][ab]["metrics"][key]["relative_mse"]
                                        for p in report["projections"].values())
                             for key in ("y_train_actual", "y_inf_full", "y_inf_trunc", "full_minus_train_noeps",
                                         "activation_coupling_term", "visual_weight_quant_term")}
        for cb in ("4", "8") for ab in ("4", "8")}
    report["complete"] = True
    report["all_identities_within_tolerance"] = all(
        b["identity_within_5e-5"] for p in report["projections"].values()
        for c in p["calibration"].values() for b in c["activation_bits"].values())
    write_json(out, report)
    print(json.dumps(report["median_relative_mse"], indent=2), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
