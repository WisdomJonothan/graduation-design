"""Compare z and Q(z) as inputs to a fixed MASQuant visual CMC, on clean CPU traces."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from safetensors import safe_open

from audit_training_inference_gap import EPS, NAMES, checked_quant, read_image_rows, stamp
from fit_widths import active_scales, checkpoint_scales, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes


PATHS = ("fp32_algebra", "native_bf16")
ARMS = ("rank02", "dense_Wv_minus_Qt", "dense_Qv_minus_Qt")
TARGETS = ("float_teacher", "train_actual_eps", "train_noeps")


class Scores:
    def __init__(self):
        self.target_sq = self.target_abs = self.z_sq = self.q_sq = 0.
        self.z_abs = self.q_abs = self.cross = self.d_sq = 0.
        self.d_resid_sq = self.d_observed_sq = 0.

    def add(self, yz, yq, target, d):
        # Use FP64 for the statistics on completed operator outputs. In FP32 algebra, d
        # comes from an independent application of C to z-qz; in BF16, d is realized.
        t = target.double()
        ez, eq = yz.double()-t, yq.double()-t
        observed = yz.double()-yq.double()
        self.target_sq += t.square().sum().item()
        self.target_abs += t.abs().sum().item()
        self.z_sq += ez.square().sum().item()
        self.q_sq += eq.square().sum().item()
        self.z_abs += ez.abs().sum().item()
        self.q_abs += eq.abs().sum().item()
        self.cross += 2*(ez*d).sum().item()
        self.d_sq += d.square().sum().item()
        self.d_observed_sq += observed.square().sum().item()
        self.d_resid_sq += (observed-d).square().sum().item()

    def finish(self):
        e = self.target_sq
        if min(e, self.target_abs) <= 0:
            raise ValueError("Zero target norm")
        measured, predicted = self.z_sq-self.q_sq, self.cross-self.d_sq
        # A nearly cancelling gain can be tiny. Scale identity residual by both SSEs + target.
        discrepancy = abs(measured-predicted)/(e + self.z_sq + self.q_sq)
        stats = {"z_relative_mse": self.z_sq/e, "qz_relative_mse": self.q_sq/e,
                 "z_relative_mae": self.z_abs/self.target_abs, "qz_relative_mae": self.q_abs/self.target_abs,
                 "target_sum_sq": e, "target_sum_abs": self.target_abs,
                 "z_sse_minus_qz_sse": measured, "observed_gain_over_target_sq": measured/e,
                 "twice_inner_product": self.cross, "D_sum_sq": self.d_sq,
                 "signed_formula_gain": predicted, "signed_formula_gain_over_target_sq": predicted/e,
                 "observed_D_sum_sq": self.d_observed_sq, "D_residual_l2_over_target_l2":
                     math.sqrt(self.d_resid_sq/e), "gain_identity_residual_scaled": discrepancy}
        if not all(math.isfinite(v) for v in stats.values()):
            raise ValueError("Nonfinite score")
        stats["gain_identity_ok"] = discrepancy <= 5e-5
        return stats


def load_bias(model, index, name, size):
    key = name.replace("model.language_model.", "model.")+".bias"
    if key not in index:
        if name.endswith("q_proj"):
            raise KeyError(f"Expected Qwen2.5-VL-3B query bias {key}")
        return None
    with safe_open(model/index[key], framework="pt", device="cpu") as sh:
        b = sh.get_tensor(key).bfloat16()
    if b.shape != (size,) or not torch.isfinite(b).all():
        raise ValueError(f"Invalid bias {name}")
    return b


def compensate(x, arm, weights, left, right):
    if arm == "rank02":
        return (x @ left) @ right
    return F.linear(x, weights[arm])


def add_visual_bias(y, bias):
    # On selected vision rows the author's masked text projection contributes its bias.
    return y if bias is None else bias+y


def evaluate(x, weight, bias, st, sv, factors, act, wq, chunk):
    n, k = weight.shape
    r = max(32, int(min(k, n)*.2))
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or
            st.dtype != torch.bfloat16 or sv.dtype != torch.bfloat16 or st.shape != (k,) or sv.shape != (k,)
            or int(factors["rank"]) != r or factors["L"].shape != (k,r) or factors["R"].shape != (r,n)):
        raise ValueError("Unexpected BF16 projection or CMC shape")
    if not torch.isfinite(st).all() or not torch.isfinite(sv).all() or (sv == 0).any():
        raise ValueError("Invalid smoothing values")
    train_scale = sv + sv.new_tensor(EPS)
    if (train_scale == 0).any():
        raise ValueError("Zero training divisor")
    wv = weight*sv
    qt = checked_quant(wq, weight*st, 4)
    qv = checked_quant(wq, wv, 4)
    lb, rb = (factors[key].bfloat16() for key in ("L", "R"))
    if not torch.isfinite(lb).all() or not torch.isfinite(rb).all():
        raise ValueError("Nonfinite CMC")
    prepared = {}
    for mode in PATHS:
        dtype = torch.float32 if mode == "fp32_algebra" else torch.bfloat16
        wt, wtc, wvc, wvs = (w.to(dtype) for w in (weight, qt, qv, wv))
        dense = {"dense_Wv_minus_Qt": wvs-wtc, "dense_Qv_minus_Qt": wvc-wtc}
        prepared[mode] = (wt, wtc, wvc, wvs, dense, lb.to(dtype), rb.to(dtype))
    arms = {(a, m, c, t): Scores() for a in (4,8) for m in PATHS for c in ARMS for t in TARGETS}
    closures = {(a, m, c): [0.,0.] for a in (4,8) for m in PATHS for c in ARMS[1:]}
    control = {m: {"a16_equal_input_rows": 0, "a16_rank02_equal_output_cells": 0,
                   "a4_rank0_equal_output_cells": 0, "a8_rank0_equal_output_cells": 0} for m in PATHS}
    for xx in x.split(chunk):
        z = xx/sv
        ztrain = xx/train_scale
        q, qtrain = {}, {}
        for bits in (4,8):
            act.change_n_bits(bits)
            q[bits] = checked_quant(act, z, bits)
            qtrain[bits] = q[bits] if torch.equal(z,ztrain) else checked_quant(act,ztrain,bits)
        act.change_n_bits(16)
        q16 = act(z)
        if not torch.equal(q16,z):
            raise ValueError("Author A16 bypass changed the activation")
        for mode in PATHS:
            teacher_w, wt, wvision, wsmooth, dense, l, rr = prepared[mode]
            native = mode == "native_bf16"
            dtype = wt.dtype
            b = bias if native else None
            # Standardized algebra excludes common bias, as in the preceding audit. Native
            # BF16 restores the model bias, BF16 GEMM boundaries and order of post-GEMM adds.
            teacher = F.linear(xx.to(dtype),teacher_w,b)
            zz = z.to(dtype)
            correction_z = {c: compensate(zz,c,dense,l,rr) for c in ARMS}
            bypass = q16.to(dtype)
            a16_main = add_visual_bias(F.linear(bypass,wt), b)
            if not torch.equal(a16_main+correction_z["rank02"], a16_main+compensate(bypass,"rank02",dense,l,rr)):
                raise ValueError(f"{mode}: finite-rank A16 input switch changed outputs")
            control[mode]["a16_equal_input_rows"] += len(xx)
            control[mode]["a16_rank02_equal_output_cells"] += teacher.numel()
            for bits in (4,8):
                qa = q[bits].to(dtype)
                main = add_visual_bias(F.linear(qa,wt), b)
                # Independent empty-rank matrix multiplies for z and qz; both must recover main exactly.
                for a in (zz,qa):
                    rank0 = (a @ l[:,:0]) @ rr[:0]
                    if not torch.equal(main+rank0, main):
                        raise ValueError(f"{mode}: nonzero rank-zero effect")
                control[mode][f"a{bits}_rank0_equal_output_cells"] += main.numel()
                surrogate = add_visual_bias(F.linear(qa,wvision), b)
                actual = surrogate if qtrain[bits] is q[bits] else add_visual_bias(
                    F.linear(qtrain[bits].to(dtype),wvision), b)
                targets = dict(float_teacher=teacher,train_noeps=surrogate,train_actual_eps=actual)
                for arm in ARMS:
                    yz = main+correction_z[arm]
                    yq = main+compensate(qa,arm,dense,l,rr)
                    # For the actual rounded BF16 graph, subtraction must follow both
                    # output roundings. Replacing that difference with (z-qz)LR is invalid.
                    d = (yz.double()-yq.double() if native else
                         compensate(zz-qa,arm,dense,l,rr).double())
                    for target, value in targets.items():
                        arms[bits,mode,arm,target].add(yz,yq,value,d)
                    if arm != "rank02":
                        direct = (surrogate if arm == "dense_Qv_minus_Qt" else
                                  add_visual_bias(F.linear(qa,wsmooth), b))
                        clos = closures[bits,mode,arm]
                        clos[0] += (yq.double()-direct.double()).square().sum().item()
                        clos[1] += direct.double().square().sum().item()
    return {
        "rank": r, "native_uses_model_bias": bias is not None, "controls": control,
        "scores": {str(a): {m: {c: {t: arms[a,m,c,t].finish() for t in TARGETS}
                                 for c in ARMS} for m in PATHS} for a in (4,8)},
        "dense_closure_relative_l2": {str(a): {m: {c: math.sqrt(closures[a,m,c][0]/closures[a,m,c][1])
                                                    for c in ARMS[1:]} for m in PATHS} for a in (4,8)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home()/"masquant-repro")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True, help="Completed training-inference-gap.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--chunk", type=int, default=128)
    args = p.parse_args()
    if min(args.threads,args.chunk) < 1:
        p.error("Expected positive threads and chunk")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    _, act, wq = setup(args.root)
    previous = json.loads(args.previous.read_text())
    old = previous["protocol"]
    manifest = args.traces/"capture.json"
    capture = json.loads(manifest.read_text())
    if (not previous["complete"] or not previous["all_identities_within_tolerance"] or
            sha256(manifest) != old["trace_sha256"] or
            tuple(old["names"]) != NAMES or capture["samples"] != 128 or capture["dtype"] != "bfloat16"):
        raise ValueError("Prior report, canonical projections and capture manifest must match")
    model = Path(capture["model"])
    index_file = model/"model.safetensors.index.json"
    if sha256(index_file) != old["model_index_sha256"]:
        raise ValueError("Different model index")
    weights_index = json.loads(index_file.read_text())["weight_map"]
    shapes = projection_shapes(capture["model_config"])
    features, counts, inputs_sha = read_image_rows(args.traces, capture, shapes)
    if inputs_sha != old["selected_inputs_sha256"] or counts != [8]*128:
        raise ValueError("Expected the same 1024 vision tokens as the preceding audit")
    for name, digest in old["author_sources"].items():
        if sha256(args.root/"author/masquant/quantize"/name) != digest:
            raise ValueError(f"Different author source: {name}")
    runs = {}
    for bits in (4,8):
        path, scales = checkpoint_scales(args.root,bits)
        cp = args.root/f"results/w4a{bits}-work/cmc-rank02.pt"
        if sha256(path) != old["sources"][str(bits)]["smooth_sha256"] or stamp(cp) != old["sources"][str(bits)]["cmc"]:
            raise ValueError(f"Changed checkpoint for calA{bits}")
        runs[bits] = (scales, torch.load(cp,map_location="cpu",mmap=True,weights_only=True)["vision"])
    sources = {n: sha256(Path(__file__).with_name(n)) for n in
               ("audit_cmc_input_counterfactual.py","audit_training_inference_gap.py","fit_widths.py")}
    if (sources["audit_training_inference_gap.py"] != old["source_sha256"] or
            sources["fit_widths.py"] != old["fit_widths_sha256"]):
        raise ValueError("Different shared audit helpers")
    protocol = {"sources": sources, "previous_sha256": sha256(args.previous), "selected_inputs_sha256": inputs_sha,
                "threads": args.threads, "chunk": args.chunk, "torch": str(torch.__version__)}
    notes = {
        "scope": "Six fixed local BF16 teacher projections, 1024 clean visual rows, global per-token A4/A8, "
                 "authors' W4 and matched CMC(.2). No fitting or layer-to-layer propagation.",
        "routes": "Yz=main(qz)+CMC(z); Yq=main(qz)+CMC(qz). D=Yz-Yq. Positive signed gain means "
                  "qz routing reduces squared error to the specified target. Each target supplies its own denominator.",
        "targets": "float_teacher uses W; train_actual_eps uses Q(x/(sv+BF16(1e-5))) with Qv. "
                   "train_noeps uses qz with Qv. Closer to the train proxy alone does not demonstrate recovery.",
        "paths": "FP32 uses BF16-valued operands and runtime factors promoted to FP32, no common bias. "
                 "D is independently computed as C(z-qz). Native CPU BF16 rounds every GEMM and addition, "
                 "restores query bias at the masked-text add before CMC, and uses FP64 subtraction of "
                 "the realized BF16 outputs for D. Teacher is the corresponding CPU float-model projection.",
        "oracles": "Quant_cmc=0 dense C=Wv-Qt and quant_cmc=1 dense C=Qv-Qt; subtraction uses the path dtype. "
                   "Dense branches do not use, refit or replace the stored rank-.2 CMC. Dense qz-arm closure "
                   "compares with a single F.linear(qz,Wv) or F.linear(qz,Qv), with native bias added.",
        "identity": "SSE(z)-SSE(qz) = 2*<Yz-T,D> - ||D||^2. FP64 sums after path computation. "
                    "Native identity tests realized differences; FP32 additionally tests independent C(z-qz).",
    }
    out = args.output
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():
        report = json.loads(out.read_text())
        if report["protocol"] != protocol or list(report["projections"]) != list(NAMES[:len(report["projections"])]):
            raise ValueError("Existing output uses a different protocol or projection order")
    else:
        report = {"protocol":protocol, "description":notes, "projections":{}, "complete":False}
    for i,name in enumerate(NAMES,1):
        if name in report["projections"]:
            continue
        print(f"[{i}/6] {name} start",flush=True)
        w = load_weight(model,weights_index,name,"cpu")
        if w.shape != shapes[name]:
            raise ValueError(f"Unexpected model shape {name}")
        bias = load_bias(model,weights_index,name,w.shape[0])
        row = {}
        for bits,(scales,bank) in runs.items():
            st,sv = active_scales(scales,name,w)
            new = evaluate(features[name],w,bias,st,sv,bank[name],act,wq,args.chunk)
            for ab in ("4","8"):
                prior = previous["projections"][name]["calibration"][str(bits)]["activation_bits"][ab]
                actual = new["scores"][ab]["fp32_algebra"]["rank02"]["float_teacher"]["z_relative_mse"]
                expected = prior["metrics"]["y_inf_trunc"]["relative_mse"]
                if not math.isclose(actual,expected,rel_tol=2e-4,abs_tol=1e-8):
                    raise ValueError(f"Original z baseline differs: {name} cal{bits}/A{ab} {actual} vs {expected}")
            row[str(bits)] = new
        report["projections"][name] = row
        write_json(out,report)
        print(f"[{i}/6] {name} saved",flush=True)
    summary = {}
    for cb in ("4","8"):
        for ab in ("4","8"):
            cell = {}
            for mode in PATHS:
                cell[mode] = {}
                for target in TARGETS:
                    values = [row[cb]["scores"][ab][mode]["rank02"][target]["observed_gain_over_target_sq"]
                              for row in report["projections"].values()]
                    cell[mode][target] = {"median_paired_gain": median(values),
                                          "qz_better_projections": sum(v>0 for v in values),
                                          "projections":len(values)}
            summary[f"cal{cb}_act{ab}"] = cell
    report["finite_rank_summary"] = summary
    report["all_gain_identities_ok"] = all(s["gain_identity_ok"] for row in report["projections"].values()
        for cal in row.values() for ab in cal["scores"].values() for mode in ab.values()
        for arm in mode.values() for s in arm.values())
    report["complete"] = True
    write_json(out,report)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
