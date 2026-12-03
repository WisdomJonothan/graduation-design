"""Held-out local CMC refits on fixed VL-3B A8-smoothed, modal-group64 projections (CPU)."""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from audit_training_inference_gap import NAMES, checked_quant, read_image_rows, stamp, update_digest
from fit_widths import active_scales, checkpoint_scales, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes


SCALE_SHA = "7ba53f1ef4f3c5d0aa110c1a8099013eee114a3caf1c64613babdde8c973d638"
MAP_SHA = "bfb7e957e77d7289ac10be18878dd0dac8a50ba5e6ddf66e27c6d9ac75148621"
INPUT_SHA = "8b54cd0739dc5800b3b500f5e085665c33320b0a13dffa36db5a04eca4e0ce18"
ARMS = ("original_z", "original_qz", "refit_teacher_z", "refit_teacher_qz", "refit_weight_z",
        "refit_teacher_residual")
N_FIT, N_IMAGE_ROWS = 64, 8


def squared(x):
    return x.square().sum().item()


def coefficient_sq(left, right):
    # ||LR||_F^2 without materializing the full coefficient matrix.
    return ((left.T @ left) * (right @ right.T)).sum().item()


class RidgeDesign:
    def __init__(self, train_rows):
        self.b = train_rows.double()
        n, k = self.b.shape
        self.lam = .001*squared(self.b)/k
        if n > k or not math.isfinite(self.lam):
            raise ValueError("Expected a finite short, wide training design")
        if self.lam == 0:
            return
        h = self.b.T @ self.b
        h.diagonal().add_(self.lam)
        chol,info = torch.linalg.cholesky_ex(h)
        if info.item() != 0:
            raise ArithmeticError(f"Fixed-lambda Cholesky failed at leading minor {info.item()}: "
                                  f"train design {n}x{k}, lambda={self.lam:g}")
        a = torch.linalg.solve_triangular(chol,self.b.T,upper=False)
        q,self.upper = torch.linalg.qr(a,mode="reduced")
        self.basis = torch.linalg.solve_triangular(chol.T,q,upper=True)
        self.fitted_basis = self.b @ self.basis

    def fit(self, train_target, rank):
        e = train_target.double()
        if e.shape[0] != self.b.shape[0] or not 0 < rank <= min(e.shape):
            raise ValueError("Rank or training target size mismatch")
        if self.lam == 0:
            # No fit signal. Keep the registered resident rank/byte count, even if
            # the holdout contains nonzero inputs; there is no holdout fallback.
            e2 = squared(e)
            if not math.isfinite(e2):
                raise ValueError("Nonfinite training target for zero design")
            pair = (e.new_zeros((self.b.shape[1],rank),dtype=torch.bfloat16),
                    e.new_zeros((rank,e.shape[1]),dtype=torch.bfloat16))
            return pair, {"lambda":0., "n_fit_rows":len(e), "rank":rank, "skip_reason":"zero_fit_design_norm",
                          "zero_sse":e2, "unrestricted_ridge_data_sse":e2, "rank_ridge_data_sse":e2,
                          "unrestricted_ridge_objective":e2, "rank_ridge_objective":e2,
                          "rank_ridge_svd_theory":e2, "rank_ridge_objective_fp32":e2,
                          "pre_bf16_clamp_count":[0,0]}
        # D=chol(H)^-1 B^T E = Q (R E). Find its EXACT top left singular subspace
        # using the small row Gram of R E; no random SVD and no output-square matrix.
        core = self.upper @ e
        eig, u = torch.linalg.eigh(core@core.T)
        u = u[:,-rank:].flip(1)
        left = self.basis@u
        right = u.T@core
        e2 = squared(e)
        full_sse = squared(self.fitted_basis@core-e)
        rank_sse = squared((self.b@left)@right-e)
        ridge_obj = rank_sse + self.lam*coefficient_sq(left,right)
        predicted = e2-eig[-rank:].sum().item()
        full_obj = full_sse+self.lam*coefficient_sq(self.basis,core)
        tol = 1e-7*max(1.,e2)
        if (abs(predicted-ridge_obj) > tol or rank_sse > e2+tol or full_sse > rank_sse+tol
                or full_obj > ridge_obj+tol):
            raise ArithmeticError(f"Ridge identity/monotonicity: {full_sse}, {rank_sse}, {e2}, "
                                  f"objective={ridge_obj} theory={predicted}")
        lf,rf = left.float(),right.float()
        fp32_obj = squared((self.b.float()@lf)@rf-e.float())+self.lam*coefficient_sq(lf,rf)
        if abs(fp32_obj-predicted) > 2e-4*max(1.,e2):
            raise ArithmeticError("FP32 factorized objective disagrees with FP64 SVD identity")
        # The author's resident factors are BF16 and construction clamps to +/-65500.
        stored = tuple(a.clamp(-65500,65500).bfloat16().contiguous() for a in (left,right))
        return stored, {
            "lambda":self.lam, "n_fit_rows":len(e), "rank":rank, "zero_sse":e2,
            "unrestricted_ridge_data_sse":full_sse, "rank_ridge_data_sse":rank_sse,
            "unrestricted_ridge_objective":full_obj, "rank_ridge_objective":ridge_obj,
            "rank_ridge_svd_theory":predicted, "rank_ridge_objective_fp32":fp32_obj,
            "pre_bf16_clamp_count":[int((a.abs()>65500).sum()) for a in (left,right)],
        }


def independent_group_check(z, qa, a, order, inverse, bits):
    # A fresh author call on each visual group; restore canonical channel coordinates.
    manual = a(z.index_select(-1,order).reshape(len(z),-1,64))
    restored = manual.reshape_as(z).index_select(-1,inverse)
    if (not torch.equal(qa,restored) or a.n_bits != bits or qa.dtype != torch.bfloat16 or
            a.scale.shape != (len(z),z.shape[-1]//64,1)):
        raise ValueError(f"Wrong grouped activation route for A{bits}")


def check_size(factors, rank, shape):
    n,k = shape
    l,r = factors
    if (l.dtype != r.dtype or l.dtype != torch.bfloat16 or tuple(l.shape)!=(k,rank)
            or tuple(r.shape)!=(rank,n) or not torch.isfinite(l).all() or not torch.isfinite(r).all()):
        raise ValueError("Invalid resident factors")
    size = l.nbytes+r.nbytes
    if size != 2*rank*(k+n):
        raise ArithmeticError("Runtime BF16 byte budget changed")
    return size


def per_image(y,target):
    residual = (y.float()-target.float()).reshape(128,-1)
    return (residual.square().mean(1,dtype=torch.float64),residual.abs().mean(1,dtype=torch.float64))


def scores(y,target,norm):
    ms,ma = per_image(y,target)
    ts,ta = norm
    if (not torch.isfinite(ms).all() or not torch.isfinite(ma).all() or (ts<=0).any() or (ta<=0).any()):
        raise ValueError("Invalid norm or prediction")
    def fold(s):
        return {"mse":ms[s].mean().item(), "mae":ma[s].mean().item(),
                "relative_mse":(ms[s].sum()/ts[s].sum()).item(),
                "relative_mae":(ma[s].sum()/ta[s].sum()).item(),
                "mean_image_relative_mse":(ms[s]/ts[s]).mean().item(),
                "mean_image_relative_mae":(ma[s]/ta[s]).mean().item()}
    return {"per_image_mse":ms.tolist(),"per_image_mae":ma.tolist(),
            "fit":fold(slice(0,N_FIT)),"feature_holdout":fold(slice(N_FIT,None))}


def target_norm(target):
    t = target.float().reshape(128,-1)
    return t.square().mean(1,dtype=torch.float64),t.abs().mean(1,dtype=torch.float64)


def model_bias(model,weights,name):
    key = name.replace("model.language_model.","model.")+".bias"
    if key not in weights:
        if name.endswith("q_proj"):
            raise ValueError("Missing query bias")
        return None
    with safe_open(model/weights[key],framework="pt",device="cpu") as f:
        return f.get_tensor(key).bfloat16()


def projection(x,w,bias,scales,bank,order,act,wq,group):
    count = N_FIT*N_IMAGE_ROWS
    if x.shape[0] != 128*N_IMAGE_ROWS:
        raise ValueError("Expected eight visual rows per prompt")
    st,sv = scales
    if (not torch.isfinite(st).all() or not torch.isfinite(sv).all() or (sv==0).any() or (st==0).any()
            or st.shape != (w.shape[1],) or sv.shape != st.shape):
        raise ValueError("Invalid frozen smoothing vectors")
    inverse = torch.argsort(order)
    if order.dtype != torch.int64 or not torch.equal(order[inverse],torch.arange(w.shape[1])):
        raise ValueError("Expected complete frozen image permutation")
    qt = checked_quant(wq,w*st,4)
    z = x/sv
    rank = max(32,int(min(w.shape)*.05))
    mother_rank = max(32,int(min(w.shape)*.2))
    if (int(bank["rank"]) != mother_rank or bank["L"].shape != (w.shape[1],mother_rank)
            or bank["R"].shape != (mother_rank,w.shape[0])):
        raise ValueError("Expected the complete rank-.2 author mother bank")
    original = bank["L"][:,:rank].bfloat16().contiguous(),bank["R"][:rank].bfloat16().contiguous()
    budget = check_size(original,rank,w.shape)
    # Nothing after this boundary can change either shared regularization or the old-target fit.
    design_z = RidgeDesign(z[:count])
    legacy_target = F.linear(z[:count].float(),((w*sv)-qt).float())
    legacy,legacy_fit = design_z.fit(legacy_target,rank)
    target32 = F.linear(x.float(),w.float())
    target_b = F.linear(x,w)
    targets = {"fp32_no_bias":target32,"bf16_no_bias":target_b}
    if bias is not None:
        targets["bf16_with_model_bias"] = F.linear(x,w,bias)
    norms = {key:target_norm(t) for key,t in targets.items()}
    # The old-target refit is shared by A4 and A8; baseline prefixes already live in the mother bank.
    saved = {"weight_z":legacy}
    data = {"n_out":w.shape[0],"n_in":w.shape[1],"rank":rank,"resident_bytes_each_arm":budget,
            "teacher_per_image":{m:{"mean_square":v[0].tolist(),"mean_abs":v[1].tolist()} for m,v in norms.items()},
            "weight_target_shared_fit":legacy_fit,"original_prefix_sha256":factor_sha(original),"activation_bits":{}}
    for bits in (4,8):
        act.change_n_bits(bits)
        qa = group(z,act,order,group=64,bits=bits,inverse=inverse)
        independent_group_check(z,qa,act,order,inverse,bits)
        base32 = F.linear(qa.float(),qt.float())
        base_bf = F.linear(qa,qt)
        # Fit to standardized, bias-free FP32 residual on ONLY the first 64 prompts.
        # Adding identical mathematical bias to both maps cancels before constructing E.
        e = target32[:count]-base32[:count]
        zfit,z_info = design_z.fit(e,rank)
        qfit,q_info = RidgeDesign(qa[:count]).fit(e,rank)
        residual = z.float()-qa.float()
        residual_bf = z-qa
        residual_fit,residual_info = RidgeDesign(residual[:count]).fit(e,rank)
        residual_info["max_abs_native_input_rounding_fit"] = (
            residual[:count]-residual_bf[:count].float()).abs().max().item()
        saved[f"a{bits}_teacher_z"],saved[f"a{bits}_teacher_qz"] = zfit,qfit
        saved[f"a{bits}_teacher_residual"] = residual_fit
        table = {}
        for label,inputs,factors in zip(ARMS,(z,qa,z,qa,z,residual),(original,original,zfit,qfit,legacy,residual_fit)):
            if check_size(factors,rank,w.shape) != budget:
                raise ArithmeticError("Unequal factor storage")
            left,right = factors
            proj32 = (inputs.float()@left.float())@right.float()
            native_inputs = residual_bf if label == "refit_teacher_residual" else inputs
            proj_bf = (native_inputs@left)@right
            outputs = {"fp32_no_bias":base32+proj32,"bf16_no_bias":base_bf+proj_bf}
            if bias is not None:
                # Native visual prefill: text branch supplies bias before adding the CMC output.
                # This separate check includes the possible BF16 roundoff of the shared bias.
                outputs["bf16_with_model_bias"] = (bias+base_bf)+proj_bf
            table[label] = {m:scores(y,targets[m],norms[m]) for m,y in outputs.items()}
        data["activation_bits"][str(bits)] = {"teacher_z_fit":z_info,"teacher_qz_fit":q_info,
                                              "teacher_residual_fit":residual_info,"arms":table}
    return data,saved


def factor_sha(pair):
    h = hashlib.sha256()
    for a in pair:
        update_digest(h,a)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"masquant-repro")
    p.add_argument("--traces",type=Path,required=True)
    p.add_argument("--mapping",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,help="New/resumable experiment directory")
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--limit",type=int,choices=range(1,7),default=6,help="Number of prefix projections; same directory resumes")
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads should be positive")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    group,act,wq = setup(args.root)
    cap_path = args.traces/"capture.json"
    cap = json.loads(cap_path.read_text())
    shapes = projection_shapes(cap["model_config"])
    if cap["samples"] != 128 or cap["dtype"] != "bfloat16" or len(shapes)!=252:
        raise ValueError("Expected clean 3B VL BF16 traces")
    features,counts,inputs_sha = read_image_rows(args.traces,cap,shapes)
    if counts != [8]*128 or inputs_sha!=INPUT_SHA:
        raise ValueError("Different robustly identified feature archive or sample ordering")
    scale_path,scales = checkpoint_scales(args.root,8)
    cp = args.root/"results/w4a8-work/cmc-rank02.pt"
    m = torch.load(args.mapping,map_location="cpu",weights_only=True)
    if (sha256(args.mapping)!=MAP_SHA or sha256(scale_path)!=SCALE_SHA or
            m["metadata"]["scale_sha256"]!=SCALE_SHA or Path(m["metadata"]["cmc"]).resolve()!=cp.resolve()):
        raise ValueError("Expected matching A8 author scales, CMC source and frozen modality ordering")
    bank = torch.load(cp,map_location="cpu",mmap=True,weights_only=True)["vision"]
    model = Path(cap["model"])
    ip = model/"model.safetensors.index.json"
    index = json.loads(ip.read_text())["weight_map"]
    protocol = {"source":sha256(Path(__file__)),"trace_manifest":sha256(cap_path),"inputs":inputs_sha,
                "smoothing":SCALE_SHA,"mapping":MAP_SHA,"cmc":stamp(cp),"model_index":sha256(ip),
                "fit_evaluator":{n:sha256(Path(__file__).with_name(n)) for n in
                                 ("fit_widths.py","audit_training_inference_gap.py","qwen_vl_layout.py")},
                "runtime_sources":{"grouped":sha256(Path(inspect.getfile(group))),
                                   "quantizer":sha256(Path(inspect.getfile(type(act))))},
                "torch":str(torch.__version__),"threads":args.threads,"names":list(NAMES),
                "fit_prompt_indices":list(range(64)),"holdout_prompt_indices":list(range(64,128))}
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    report_path = root/"probe.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if protocol!=report["protocol"] or list(report["projections"])!=list(NAMES[:len(report["projections"])]):
            raise ValueError("Changed protocol or non-prefix checkpoint")
    else:
        report = {"protocol":protocol,"completed":False,"projections":{},"scope":
                  "Local clean vision-token feature holdout only. All 128 prompts had previously participated "
                  "in MAS calibration and modality ordering. Every projection uses fixed W4, A8-fitted "
                  "smoothing, original group64 visual permutation; bits only change the per-group A quantizer. "
                  "Six equal-byte local controls, including LRC/ResCom-style output refits. This probe "
                  "does not identify the cause of full-model SplitQ differences or establish novelty. "
                  "The sixth arm uses exact FP32 z-Q(z) for fitting and an actual BF16 subtraction "
                  "in BF16 execution. Its target is the same total teacher residual, not separately "
                  "isolated activation error (ResCom section 3, https://arxiv.org/html/2610.35955#S3). "
                  "No downstream labels. Main teacher residual XW-Q(z)Qt is bias-free FP32 on BF16-valued "
                  "operands. Weight-difference control uses the author's BF16 subtraction Wv-Qt. Every fit "
                  "uses lambda=.001*||B||_F^2/K from its fit design, no validation selection. "
                  "Rank=.05 prefix, floor and min rank 32. Scores use true native CPU BF16 two-step adapter, "
                  "also standardized FP32. Query bias is reported separately with its native rounding. "
                  "Per-image arrays follow trace order. Fold relative metrics pool squared/absolute target "
                  "energy; mean_image_relative metrics weight each prompt equally."}
    for pos,name in enumerate(NAMES[:args.limit],1):
        fp = root/(name+".pt")
        if name in report["projections"]:
            if sha256(fp)!=report["projections"][name]["factor_file_sha256"]:
                raise ValueError(f"Changed factor file {fp}")
            continue
        print(f"[{pos}/6] {name} start",flush=True)
        tic = time.perf_counter()
        w = load_weight(model,index,name,"cpu")
        if w.shape!=shapes[name]:
            raise ValueError(name)
        row,saved = projection(features[name],w,model_bias(model,index,name),active_scales(scales,name,w),
                               bank[name],m["mappings"][name]["image"],act,wq,group)
        payload = {"name":name,"pairs":{key:{"L":p[0],"R":p[1]} for key,p in saved.items()}}
        if fp.exists():
            prior = torch.load(fp,map_location="cpu",weights_only=True)
            if (prior["name"]!=name or set(prior["pairs"])!=set(saved) or
                    any(not torch.equal(a,prior["pairs"][key][s]) for key,pair in saved.items()
                        for a,s in zip(pair,("L","R")))):
                raise ValueError(f"Unregistered different factor file {fp}")
        else:
            tmp = fp.with_suffix(".pt.partial")
            torch.save(payload,tmp)
            tmp.replace(fp)
        row["factor_file_sha256"] = sha256(fp)
        row["seconds"] = time.perf_counter()-tic
        report["projections"][name] = row
        write_json(report_path,report)
        print(f"[{pos}/6] {name} saved, {row['seconds']:.1f}s",flush=True)
    report["completed"] = len(report["projections"])==len(NAMES)
    report["holdout_median_projection_relative_mse_bf16_no_bias"] = {
        ab:{arm:median(row["activation_bits"][ab]["arms"][arm]["bf16_no_bias"]["feature_holdout"]["relative_mse"]
                       for row in report["projections"].values()) for arm in ARMS} for ab in ("4","8")}
    write_json(report_path,report)
    print(json.dumps(report["holdout_median_projection_relative_mse_bf16_no_bias"]),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
