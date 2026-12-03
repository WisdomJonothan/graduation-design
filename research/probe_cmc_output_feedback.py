"""CPU-only clean-feature comparison of output feedback against the frozen MASQuant CMC."""

import argparse
import inspect
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F

from audit_training_inference_gap import NAMES, checked_quant, read_image_rows, stamp
from fit_widths import active_scales, checkpoint_scales, load_weight, setup, sha256, write_json
from probe_actual_residual_refit import (INPUT_SHA, MAP_SHA, SCALE_SHA, check_size, factor_sha,
                                        independent_group_check, model_bias, scores, target_norm)
from qwen_vl_layout import projection_shapes


ARMS = ("no_cmc", "original_cmc", "feedback_original_r", "feedback_macmatch",
        "coordinate_replacement", "feedback_pca")
BITS = (4, 8, 16)
FIT_ROWS = 64*8


def orth_rows(r):
    # The unpivoted QR preserves the row-prefix span, even though it changes its basis.
    q, tri = torch.linalg.qr(r.double().T, mode="reduced")
    singular = torch.linalg.svdvals(tri)
    tol = singular[0] * max(r.shape) * torch.finfo(torch.float64).eps
    if singular[-1] <= tol:
        raise ValueError("Rank-deficient CMC prefix: this protocol requires the specified row-space rank")
    signs = torch.where(tri.diagonal() >= 0, 1., -1.)
    return (q * signs).contiguous(), (singular[-1]/singular[0]).item()


def pca_fit(e, rank):
    # Select on only 512 fitting rows. Avoid an NxN matrix for the 11008-wide gate.
    e = e.double()
    eigen, u = torch.linalg.eigh(e @ e.T)
    lead = eigen[-rank:].flip(0)
    if lead[-1] <= lead[0] * max(e.shape) * torch.finfo(torch.float64).eps:
        raise ValueError("Calibration residual has insufficient numerical rank for the PCA control")
    v = (e.T @ u[:, -rank:].flip(1)) / lead.sqrt()
    v = torch.linalg.qr(v, mode="reduced").Q
    residual = e - (e @ v) @ v.T
    tail = eigen[:-rank].sum()
    torch.testing.assert_close(residual.square().sum(), tail, rtol=1e-8, atol=1e-8)
    return v.contiguous()


def feedback_coefficients(w, v):
    defect = torch.linalg.matrix_norm(v.T @ v - torch.eye(v.size(1), dtype=v.dtype), 2).item()
    if defect > 1e-9:
        raise ValueError(f"Nonorthogonal reference basis {defect}")
    a = w.double().T @ v
    ideal = (a.float().contiguous(), v.T.float().contiguous())
    stored = tuple(t.bfloat16().contiguous() for t in (a, v.T))
    check_size(stored, v.size(1), w.shape)
    ar, rr = stored
    if rr.T.untyped_storage().data_ptr() != rr.untyped_storage().data_ptr():
        raise ArithmeticError("Runtime feedback view copied the stored R")
    if ar.untyped_storage().nbytes() + rr.untyped_storage().nbytes() != 2*v.size(1)*sum(w.shape):
        raise ArithmeticError("A/R have extra backing storage")
    return ideal, stored, {"ideal_orthogonality_defect": defect, "stored_R_transpose_shares_storage": True,
                           "bf16_orthogonality_defect": torch.linalg.matrix_norm(
                               rr.float() @ rr.float().T - torch.eye(rr.size(0)), 2).item()}


def run_feedback(x, main, bias, coeff):
    a, r = coeff
    prebias = main if bias is None else main - bias
    return main + (x @ a - prebias @ r.T) @ r


def row_sse(y, t):
    return (y.float()-t.float()).square().sum(-1, dtype=torch.float64)


def compare_rows(y, old, target):
    delta = row_sse(y, target) - row_sse(old, target)
    strict = (delta > 0).reshape(128,8).sum(1)
    return {"strict_worse_row_count_by_image": strict.tolist(), "strict_worse_rows": int(strict.sum()),
            "strict_worse_row_fraction": strict.sum().item()/delta.numel(),
            "max_positive_row_sse_change": delta.clamp_min(0).max().item(),
            "fit_worse_fraction": strict[:64].sum().item()/FIT_ROWS,
            "feature_holdout_worse_fraction": strict[64:].sum().item()/FIT_ROWS}


def check_strong_bound(target, main, old, repaired, reference_r):
    # Identity relative to FULL old CMC only for its FULL (unrounded QR) row space.
    diff = target - old
    old_sse = row_sse(old, target)
    fb_sse = row_sse(repaired, target)
    protected = (diff @ reference_r.T).square().sum(1, dtype=torch.float64)
    main_sse = row_sse(main, target)
    denom = torch.maximum(old_sse, main_sse) + target.float().square().sum(1, dtype=torch.float64)*1e-7 + 1e-12
    identity_err = (old_sse - fb_sse - protected).abs()/denom
    bound_err = (fb_sse-old_sse).clamp_min(0)/denom
    if not torch.isfinite(identity_err).all() or identity_err.max() > 5e-4 or bound_err.max() > 5e-4:
        raise ArithmeticError(f"Original-CMC comparison failed: identity {identity_err.max()}, bound {bound_err.max()}")
    return {"max_scaled_pythagorean_residual": identity_err.max().item(),
            "max_scaled_positive_row_sse_change": bound_err.max().item(), "tolerance": 5e-4,
            "positive_rows_strict": int((fb_sse>old_sse).sum()), "positive_rows_beyond_tolerance": 0}


def size_info(rank, k, n, kind):
    if kind == "none":
        return {"bytes": 0, "macs_per_vision_row": 0}
    if kind == "coordinates":
        return {"channels": rank, "int64_index_bytes": 8*rank, "bytes": rank*(2*k+8),
                "macs_per_vision_row": rank*k}
    return {"rank": rank, "bytes": 2*rank*(k+n), "macs_per_vision_row": rank*(k+(2 if kind=="feedback" else 1)*n)}


def run_projection(x, w, b, smooth, bank, order, act, wq, group, reference=None):
    n,k = w.shape
    rank = max(32, int(min(n,k)*.05))
    mother = max(32, int(min(n,k)*.2))
    small = rank*(k+n)//(k+2*n)
    if x.shape != (1024,k) or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 traces for 128 images, eight rows each")
    if int(bank["rank"]) != mother or bank["L"].shape != (k,mother) or bank["R"].shape != (mother,n):
        raise ValueError("Unexpected CMC mother bank")
    l,r = bank["L"][:,:rank].bfloat16().contiguous(),bank["R"][:rank].bfloat16().contiguous()
    budget = check_size((l,r),rank,w.shape)
    prefix_sha = factor_sha((l,r))
    if reference and prefix_sha != reference["original_prefix_sha256"]:
        raise ValueError("Original runtime CMC prefix differs from the earlier frozen 6-projection probe")
    st,sv = smooth
    if (st.shape != (k,) or sv.shape != (k,) or not torch.isfinite(st).all() or
            not torch.isfinite(sv).all() or (st==0).any() or (sv==0).any()):
        raise ValueError("Invalid smoothing scales")
    inverse = torch.argsort(order)
    if order.dtype != torch.int64 or not torch.equal(order[inverse],torch.arange(k)):
        raise ValueError("Changed frozen modality order")
    z = x/sv
    qt = checked_quant(wq,w*st,4)
    full_v, ratio = orth_rows(r)
    coord_count = min(n,budget//(2*k+8))
    if not 0 < small <= rank or not 0 < coord_count <= n:
        raise ValueError("Invalid MAC or coordinate budget")
    # The ideal coefficient uses unrounded FP64 V. Store exactly two BF16 operands for runtime.
    bundles = {}
    saved = {}
    basis_info = {"old_R_smallest_over_largest_singular_value":ratio}
    for arm,v in (("feedback_original_r",full_v), ("feedback_macmatch",full_v[:,:small])):
        ideal,stored,info = feedback_coefficients(w,v)
        bundles[arm] = (ideal,stored)
        saved[arm] = {"A":stored[0],"R":stored[1]}
        basis_info[arm] = info
    raw = torch.linalg.vector_norm(r.double() - (r.double() @ full_v) @ full_v.T) / torch.linalg.vector_norm(r.double())
    prefix = r[:small].double()
    prefix_v = full_v[:,:small]
    short = torch.linalg.vector_norm(prefix-(prefix@prefix_v)@prefix_v.T)/torch.linalg.vector_norm(prefix)
    if max(raw.item(),short.item()) > 1e-9:
        raise ArithmeticError("QR span does not reconstruct its original CMC rows")
    basis_info.update(full_span_residual=raw.item(),prefix_span_residual=short.item())
    arm_costs = {"no_cmc":size_info(0,k,n,"none"),"original_cmc":size_info(rank,k,n,"cmc"),
                 "feedback_original_r":size_info(rank,k,n,"feedback"),"feedback_macmatch":size_info(small,k,n,"feedback"),
                 "coordinate_replacement":size_info(coord_count,k,n,"coordinates"),"feedback_pca":size_info(rank,k,n,"feedback")}
    if (arm_costs["feedback_macmatch"]["macs_per_vision_row"] > arm_costs["original_cmc"]["macs_per_vision_row"]
            or arm_costs["coordinate_replacement"]["bytes"] > budget):
        raise ArithmeticError("Registered controls exceed their budgets")
    target32 = F.linear(x.float(),w.float())
    target_bf = F.linear(x,w)
    old32 = (z.float() @ l.float()) @ r.float()
    old_bf = (z @ l) @ r
    result = {"shape_out_in":[n,k],"original_prefix_sha256":prefix_sha,"costs":arm_costs,
              "frozen_bases":basis_info,"named_bias_present":b is not None,"activation_bits":{}}
    for bits in BITS:
        act.change_n_bits(bits)
        qa = group(z,act,order,group=64,bits=bits,inverse=inverse)
        if bits < 16:
            independent_group_check(z,qa,act,order,inverse,bits)
        elif not torch.equal(qa,z) or not torch.equal(act(z),z):
            raise ValueError("A16 must return the original BF16 smooth activation exactly")
        m32,m_bf = F.linear(qa.float(),qt.float()),F.linear(qa,qt)
        e_fit = target32[:FIT_ROWS]-m32[:FIT_ROWS]
        v = pca_fit(e_fit,rank)
        ideal,stored,info = feedback_coefficients(w,v)
        bundles["feedback_pca"] = (ideal,stored)
        saved[f"feedback_pca_a{bits}"] = {"A":stored[0],"R":stored[1]}
        energy = e_fit.square().sum(0,dtype=torch.float64)
        idx = torch.argsort(energy,descending=True,stable=True)[:coord_count].clone()
        picked_w = w.index_select(0,idx).contiguous()
        if (idx.untyped_storage().nbytes()+picked_w.untyped_storage().nbytes()
                != arm_costs["coordinate_replacement"]["bytes"]):
            raise ArithmeticError("Coordinate control exceeds registered resident storage")
        saved[f"coordinate_a{bits}"] = {"weight_rows":picked_w,"indices_int64":idx}
        table = {"pca_basis":info,"arms":{arm:{} for arm in ARMS},"strong_bound":{}}
        for native in (False,True):
            inputs = x if native else x.float()
            base = m_bf if native else m32
            corr = old_bf if native else old32
            target = target_bf if native else target32
            for with_bias in ([False,True] if b is not None else [False]):
                bias = (b if native else b.float()) if with_bias else None
                # Author visual host receives text-branch bias before the CMC summation.
                main = bias + base if with_bias else base
                y = F.linear(inputs,w if native else w.float(),bias) if with_bias else target
                original = main + corr
                norm = target_norm(y)
                mode = ("bf16" if native else "ideal_fp32") + ("_with_model_bias" if with_bias else "_no_bias")
                for arm in ARMS:
                    if arm == "original_cmc":
                        out = original
                    elif arm == "no_cmc":
                        out = main
                    elif arm == "coordinate_replacement":
                        out = main.clone()
                        out[:,idx] = F.linear(inputs,picked_w if native else picked_w.float(),
                                              bias.index_select(0,idx) if with_bias else None)
                    else:
                        coeff = bundles[arm][int(native)]
                        out = run_feedback(inputs, main, bias, coeff)
                        if arm == "feedback_original_r" and not native:
                            table["strong_bound"][mode] = check_strong_bound(y, main, original, out, coeff[1])
                    metrics = scores(out,y,norm)
                    metrics["vs_original_cmc"] = compare_rows(out,original,y)
                    table["arms"][arm][mode] = metrics
                    if mode == "bf16_no_bias" and arm == "original_cmc" and bits < 16 and reference:
                        old = reference["activation_bits"][str(bits)]["arms"]["original_z"][mode]
                        for fold in ("fit","feature_holdout"):
                            if not math.isclose(metrics[fold]["relative_mse"],old[fold]["relative_mse"],
                                                rel_tol=2e-6,abs_tol=2e-9):
                                raise ValueError("Native original CMC score differs from the previous probe")
        result["activation_bits"][str(bits)] = table
    return result,saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"masquant-repro")
    p.add_argument("--traces",type=Path,required=True)
    p.add_argument("--mapping",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True,help="Earlier completed six-arm residual-refit probe.json")
    p.add_argument("--output",type=Path,required=True,help="Separate resumable stage directory")
    p.add_argument("--limit",type=int,choices=range(1,7),default=6)
    p.add_argument("--threads",type=int,default=6)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Expected positive --threads")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    group,act,wq = setup(args.root)
    old = json.loads(args.reference.read_text())
    hist = old["protocol"]
    if not old["completed"] or list(old["projections"])!=list(NAMES):
        raise ValueError("Expected the completed reference with all six registered projections")
    helpers = {name:sha256(Path(__file__).with_name(name)) for name in hist["fit_evaluator"]}
    runtime = {"grouped":sha256(Path(inspect.getfile(group))),"quantizer":sha256(Path(inspect.getfile(type(act))))}
    old_script = sha256(Path(__file__).with_name("probe_actual_residual_refit.py"))
    if helpers!=hist["fit_evaluator"] or runtime!=hist["runtime_sources"] or old_script!=hist["source"]:
        raise ValueError("Place the byte-identical helpers from the archived refit stage beside this script")
    manifest = args.traces/"capture.json"
    cap = json.loads(manifest.read_text())
    shapes = projection_shapes(cap["model_config"])
    if cap["samples"]!=128 or cap["dtype"]!="bfloat16" or len(shapes)!=252 or sha256(manifest)!=hist["trace_manifest"]:
        raise ValueError("Expected the previously measured BF16 captures")
    x,counts,digest = read_image_rows(args.traces,cap,shapes)
    scale_path,scales = checkpoint_scales(args.root,8)
    model = Path(cap["model"])
    ip = model/"model.safetensors.index.json"
    weights = json.loads(ip.read_text())["weight_map"]
    cp = args.root/"results/w4a8-work/cmc-rank02.pt"
    mapping = torch.load(args.mapping,map_location="cpu",weights_only=True)
    if (counts!=[8]*128 or digest!=INPUT_SHA or sha256(scale_path)!=SCALE_SHA or sha256(args.mapping)!=MAP_SHA
            or sha256(ip)!=hist["model_index"] or mapping["metadata"]["scale_sha256"]!=SCALE_SHA
            or Path(mapping["metadata"]["cmc"]).resolve()!=cp.resolve()):
        raise ValueError("Changed input rows, model index, scales, or mapping")
    bank = torch.load(cp,map_location="cpu",weights_only=True,mmap=True)["vision"]
    protocol = {"source":sha256(Path(__file__)),"reference":sha256(args.reference),"helpers":helpers,
                "refit_helper":old_script,"runtime_sources":runtime,"trace_manifest":sha256(manifest),"inputs":digest,
                "mapping":MAP_SHA,"scale":SCALE_SHA,"cmc":stamp(cp),"model_index":sha256(ip),
                "torch":str(torch.__version__),"cpu_threads":args.threads,"order":list(NAMES),"bits":list(BITS),
                "fit_image_indices":[0,63],"exploratory_feature_holdout_image_indices":[64,127]}
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    path = root/"feedback.json"
    if path.exists():
        report = json.loads(path.read_text())
        if report["protocol"]!=protocol or list(report["projections"])!=list(NAMES[:len(report["projections"])]):
            raise ValueError("Existing run used different sources, settings or projection order")
    else:
        report = {"protocol":protocol,"scope":
                  "Six frozen local vision projections at W4 with A4/A8/A16. Frozen A8 scales and modal "
                  "group64 mapping. 8 visual tokens per image. Only PCA and coordinate arms use the first 64 "
                  "images for selection. All 128 were previously used in smoothing and the feature holdout "
                  "has been viewed repeatedly. Original CMC row-space feedback needs zero additional fitting. "
                  "Teacher is the physical W on the same original X, with separately reported common bias. "
                  "Ideal FP32 uses unrounded FP64-constructed coefficients cast directly to FP32 and original "
                  "BF16 CMC operands promoted to FP32. Native BF16 uses two stored BF16 matrices after FP64 "
                  "construction, native BF16 GEMMs, subtractions and additions. BF16 pointwise non-increase is "
                  "not guaranteed. MACs describe additional branch products per actual vision token, excluding "
                  "main/elementwise/memory/layout costs; multiply by 2 for nominal GEMM FLOPs. R transpose "
                  "is a view in Python; hardware/library temporary buffers are not measured. No CUDA timing.",
                  "projections":{},"completed":False}
    for i,name in enumerate(NAMES[:args.limit],1):
        fp = root/(name+".pt")
        if name in report["projections"]:
            if sha256(fp)!=report["projections"][name]["factor_file_sha256"]:
                raise ValueError("Stored factor file no longer matches registered hash")
            continue
        print(f"[{i}/6] {name} starting",flush=True)
        start = time.perf_counter()
        w = load_weight(model,weights,name,"cpu")
        if tuple(w.shape)!=shapes[name]:
            raise ValueError(f"Wrong shape for {name}")
        row,saved = run_projection(x[name],w,model_bias(model,weights,name),active_scales(scales,name,w),
                                   bank[name],mapping["mappings"][name]["image"],act,wq,group,old["projections"][name])
        if fp.exists():
            prev = torch.load(fp,map_location="cpu",weights_only=True)
            if (prev["name"]!=name or prev["protocol"]!=protocol or set(prev["arms"])!=set(saved) or
                any(set(pair)!=set(prev["arms"][arm]) or any(not torch.equal(t,prev["arms"][arm][key])
                    for key,t in pair.items()) for arm,pair in saved.items())):
                raise ValueError("Found a different unregistered factor file")
        else:
            tmp = fp.with_suffix(".pt.partial")
            torch.save({"name":name,"protocol":protocol,"arms":saved},tmp)
            tmp.replace(fp)
        row.update(factor_file_sha256=sha256(fp),seconds=time.perf_counter()-start)
        report["projections"][name] = row
        write_json(path,report)
        print(f"[{i}/6] {name} committed in {row['seconds']:.1f}s",flush=True)
    report["completed"] = len(report["projections"])==len(NAMES)
    report["median_projection_feature_holdout_relative_mse_native_model_bias"] = {
        str(bits):{arm:median(v["activation_bits"][str(bits)]["arms"][arm][
            "bf16_with_model_bias" if v["named_bias_present"] else "bf16_no_bias"]["feature_holdout"]["relative_mse"]
                        for v in report["projections"].values()) for arm in ARMS} for bits in BITS}
    write_json(path,report)
    print(json.dumps(report["median_projection_feature_holdout_relative_mse_native_model_bias"]),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
