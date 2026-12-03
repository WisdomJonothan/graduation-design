"""Small CPU end-to-end fixture using the author's quantizer and the archived group64 dispatcher."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from probe_cmc_output_feedback import ARMS, feedback_coefficients, orth_rows, run_feedback, run_projection


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--author", type=Path, required=True, help="Directory containing quantize/quantizer.py")
    p.add_argument("--group-dir", type=Path, required=True, help="Directory containing group_a4.py")
    args = p.parse_args()
    sys.path[:0] = [str(args.author), str(args.group_dir)]
    from quantize.quantizer import UniformAffineQuantizer
    from group_a4 import grouped

    torch.set_num_threads(1)
    torch.manual_seed(99103)
    k,n,r = 64,96,32
    x = torch.randn(1024,k).bfloat16()
    w = torch.randn(n,k).bfloat16()
    b = torch.randn(n).bfloat16()
    smooth = torch.linspace(.9,1.3,k).bfloat16(),torch.linspace(.6,1.7,k).bfloat16()
    bank = {"rank":r, "L":torch.randn(k,r).double()*.05, "R":torch.randn(r,n).double()*.25}
    act = UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method="per_token")
    wq = UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method="per_channel")
    order = torch.randperm(k)
    row,saved = run_projection(x,w,b,smooth,bank,order,act,wq,grouped)
    changed = x.clone()
    changed[512:] *= 3
    _,saved_changed = run_projection(changed,w,b,smooth,bank,order,act,wq,grouped)
    assert len(saved)==8 and all(torch.equal(t,saved_changed[arm][key])
                                 for arm,pair in saved.items() for key,t in pair.items())
    mode = "ideal_fp32_with_model_bias"
    by_bits = {}
    for bits,table in row["activation_bits"].items():
        assert set(table["arms"])==set(ARMS)
        assert all(set(arm)=={"bf16_no_bias","bf16_with_model_bias","ideal_fp32_no_bias",mode}
                   for arm in table["arms"].values())
        assert all(t["positive_rows_beyond_tolerance"]==0 for t in table["strong_bound"].values())
        by_bits[bits] = table["strong_bound"][mode]
    v,_ = orth_rows(bank["R"].bfloat16())
    wf = w.float()
    qt = (wf*4).round()/4
    m = F.linear(x.float(),qt,b.float())
    ideal,_,_ = feedback_coefficients(w,v)
    old = m + (x.float() @ ((wf-qt).T @ v.float())) @ v.float().T
    fb = run_feedback(x.float(),m,b.float(),ideal)
    torch.testing.assert_close(fb,old,atol=4e-5,rtol=4e-5)
    # A full-rank CMC on its registered output space. These exactly representable inputs
    # lie in the null space of L, so the native old CMC is perfect on these particular rows.
    wx = torch.randint(-7,8,(n,k)).bfloat16()
    xx = torch.randint(-7,8,(128,k)).bfloat16()
    wx[:,0] = 7
    xx[:,0] = 7
    xx[:,-r:] = 0
    edge_left = torch.zeros(k,r,dtype=torch.bfloat16)
    edge_left[-r:] = torch.eye(r,dtype=torch.bfloat16)
    base = F.linear(xx,wx)
    assert torch.equal(base,F.linear(xx,wx)+((xx@edge_left)@bank["R"].bfloat16()))
    _,stored,_ = feedback_coefficients(wx,v)
    repaired = run_feedback(xx,base,None,stored)
    violations = (repaired!=base).any(1).sum().item()
    assert violations > 0
    print(json.dumps({"synthetic_cpu_only":True,"n_rows":1024,"seed":99103,"strong_fp32_bound":by_bits,
                      "all_factors_independent_of_changed_holdout":True,
                      "ideal_A16_old_C_equals_delta_times_P_max_abs_error":(fb-old).abs().max().item(),
                      "native_bf16_exact_old_cmc_counterexample":{"worse_rows":violations,"rows":len(xx)}},
                     indent=2))


if __name__ == "__main__":
    main()
