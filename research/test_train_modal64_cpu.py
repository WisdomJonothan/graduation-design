"""Compare routed native BF16 outputs and STE scale/input gradients with an independent reference."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();sys.path.insert(0,str(a.stage/'source'));sys.path.append('/homeB/wujiaheng/masquant-train-group64-20261203')
    import torch
    torch.set_num_threads(1);torch.manual_seed(2)
    from quantize import int_linear
    from quantize.mas_contiguous64_activation import bind_orders
    from test_train_contiguous64_cpu import modules,outcomes,identical
    spec=importlib.util.spec_from_file_location('original_linear',a.root/'author/masquant/quantize/int_linear.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    with patch.dict(os.environ,{'inference_mode':'split_scales'}):native,model=modules(old.QuantLinear,int_linear.QuantLinear)
    qt,qv=torch.randperm(128),torch.randperm(128)
    before=torch.get_rng_state();keys=set(model.state_dict())
    bind_orders(model.act_quantizer,qt,qv)
    assert torch.equal(before,torch.get_rng_state()) and keys==set(model.state_dict())
    value=torch.randn(1,4,128,dtype=torch.bfloat16);up=torch.randn(1,4,12,dtype=torch.bfloat16)
    positions=torch.arange(4).view(1,4,1).expand_as(value)
    cases={'vl':(value,(None,positions<2,positions>=2),up),'mixed':(value,(positions==0,positions==1,positions>=2),up),
           'unmasked':(value,None,up),'decode':(value[:,:1],(None,(positions<2)[:,:1],(positions>=2)[:,:1]),up[:,:1])}
    def independent(q,kind,z):
        order=qv if kind=='vision' else qt;inverse=torch.argsort(order)
        values=z.index_select(-1,order)
        return torch.cat([q(chunk) for chunk in values.split(64,dim=-1)],dim=-1).index_select(-1,inverse)
    checked=[]
    for mode in ('train','infer'):
        model.mode=mode
        for name,(x,m,g) in cases.items():
            candidate=outcomes(model,x,m,g)
            with patch.object(int_linear,'quantize_activation',independent):reference=outcomes(model,x,m,g)
            identical(candidate,reference);checked.append(mode+'/'+name)
    report={'passed':True,'cases':checked,'rng_unchanged_by_binding':True,'state_dict_keys_unchanged':True,
            'bf16_outputs_input_gradients_and_smoothing_gradients_exact':True,'independent_reference':'permutation, separate 64-channel calls to native quantizer, inverse permutation',
            'scope':'Small native-author QuantLinear with all three routes, bias and nonzero CMC; not a model-quality test.'}
    (a.stage/'modal64-cpu.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
