"""Fresh-process CPU fixture and same-GPU sequential reference/candidate comparison."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import torch
from stream_mas import convert_projection, read_cmc


def digest(t):
    return hashlib.sha256(memoryview(t.detach().contiguous().view(torch.uint8).cpu().numpy())).hexdigest()


@torch.no_grad()
def cpu_test(root):
    from quantize.int_linear import QuantLinear
    from group_a4 import grouped
    torch.manual_seed(2)
    weight_cfg=dict(n_bits=4,per_channel_axes=[0],symmetric=True,dynamic_method="per_channel",group_size=0,lwc=False,disable_zero_point=False)
    act_cfg=dict(n_bits=4,per_channel_axes=[],symmetric=True,dynamic_method="per_token")
    def make(linear):
        q=QuantLinear(copy.deepcopy(linear),weight_cfg,act_cfg,mode="infer")
        q.set_quant_state(True,True)
        return q
    records=[]
    for cmc_on in (False,True):
        n,o=128,64
        linear=torch.nn.Linear(n,o,bias=cmc_on,dtype=torch.bfloat16)
        scales=[torch.rand(n,dtype=torch.bfloat16)+.125 for _ in range(3)]
        factors={"L":torch.randn(n,12,dtype=torch.float64),"R":torch.randn(12,o,dtype=torch.float64)} if cmc_on else None
        baseline=make(linear)
        baseline.text_smooth_scale,baseline.vision_smooth_scale,baseline.audio_smooth_scale=scales
        if cmc_on:
            baseline.Lv=factors["L"].to(baseline.weight)
            baseline.Rv=factors["R"].to(baseline.weight)
        baseline.q_weight=baseline.weight_quantizer((baseline.weight.to(torch.bfloat16)*baseline.text_smooth_scale).to(baseline.weight.dtype))
        for keep in (False,True):
            candidate=make(linear)
            convert_projection(candidate,scales,factors,keep_original_on_cpu=keep)
            assert candidate.weight.untyped_storage().nbytes()==0
            assert torch.equal(baseline.q_weight,candidate.q_weight)
            if keep:
                assert torch.equal(candidate.original_weight_cpu,linear.weight)
                assert "original_weight_cpu" not in candidate.state_dict()
            perm=torch.randperm(n)
            for mod in (candidate,baseline):
                original=getattr(mod.act_quantizer,"fixture_original",mod.act_quantizer.forward)
                mod.act_quantizer.fixture_original=original
                mod.act_quantizer.forward=lambda x,oq=original:grouped(x,oq,perm)
            for length in (1,5):
                x=torch.randn(1,length,n).to(torch.bfloat16)
                image=torch.zeros_like(x,dtype=torch.bool)
                image[:,::2,:]=True
                mask=(None,image,~image)
                assert torch.equal(baseline(x,mask),candidate(x,mask))
                records.append(dict(cmc=cmc_on,keep_cold=keep,seq=length,exact=True))
    return records


def cuda_usage():
    torch.cuda.synchronize()
    return {k:round(getattr(torch.cuda,k)()/2**20,3) for k in (
        "memory_allocated","memory_reserved","max_memory_allocated","max_memory_reserved")}


def configure_group(model, mapping, root):
    import group_a4
    if len(model.model.language_model.layers)==36:
        group_a4.install(model,"shared",mapping)
    else:
        # Preserve the exact group forward; generalize only the architecture assertion.
        src=inspect.getsource(group_a4.install)
        check="assert len(modules)==252"
        assert src.count(check)==1
        namespace=dict(vars(group_a4))
        exec(src.replace(check,"assert len(modules)==7*len(model.model.language_model.layers)"),namespace)
        namespace["install"](model,"shared",mapping)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["cpu","reference","candidate"])
    p.add_argument("--root",type=Path,default=Path.home()/"masquant-repro")
    p.add_argument("--out",type=Path,required=True)
    for name in ("model","scales","cmc","mapping","inputs"):
        p.add_argument("--"+name,type=Path)
    a=p.parse_args()
    root=a.root.resolve(); author=root/"author/masquant"; out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(root),str(author)]
    if a.mode=="cpu":
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
        data=cpu_test(root)
        assert not torch.cuda.is_initialized()
        (out/"cpu.json").write_text(json.dumps(data,indent=2)); return
    assert torch.cuda.device_count()==1
    model_path=(a.model or root/"models/Qwen2.5-VL-3B-Instruct").resolve()
    cfg=json.loads((model_path/"config.json").read_text())
    n=cfg.get("text_config",cfg)["num_hidden_layers"]
    small=n==36
    assert small or n==28
    if not small and not all((a.scales,a.cmc,a.mapping,a.inputs)):
        p.error("For 7B supply its own scales, CMC, ordering and inputs")
    scales=a.scales or next((root/"results/w4a8-work/training").rglob("mas_parameters.pth"))
    cmc=a.cmc or root/"results/w4a8-work/cmc-rank02.pt"
    mapping=a.mapping or Path("/homeB/wujiaheng/masquant-group64-20261201/mapping.pt")
    inputs=a.inputs or author/"cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    assert all(f.is_file() for f in (scales,cmc,mapping,inputs))
    import main as author_main
    from quantize.int_linear import QuantLinear
    os.environ.update(inference_mode="split_scales")
    torch.cuda.reset_peak_memory_stats()
    @torch.inference_mode()
    def evaluate(llm,args,logger):
        model=llm.model.cuda().eval()
        usage={"built":cuda_usage()}
        mods=[(name,m) for name,m in model.named_modules() if isinstance(m,QuantLinear)]
        assert len(mods)==n*7 and sum(m.Lv is not None for _,m in mods)==n*6
        if a.mode=="candidate":
            assert all(m.weight.untyped_storage().nbytes()==0 and m.q_weight.is_cuda for _,m in mods)
        d=torch.load(mapping,map_location="cpu",weights_only=True)
        assert d["metadata"]["scale_sha256"]==hashlib.sha256(scales.read_bytes()).hexdigest()
        assert set(d["mappings"])==set(name for name,_ in mods)
        configure_group(model,d["mappings"],root)
        fingerprints={name:{k:digest(getattr(m,k)) for k in ("q_weight","Lv","Rv","bias") if getattr(m,k) is not None} for name,m in mods}
        (out/"fingerprints.json").write_text(json.dumps(fingerprints))
        data=torch.load(inputs,map_location="cpu",mmap=True,weights_only=False)
        ids=sorted(set([0,1,min(range(len(data)),key=lambda i:data[i]["input_ids"].shape[-1]),max(range(len(data)),key=lambda i:data[i]["input_ids"].shape[-1])]))
        traces={}
        handles=[]
        for lno,layer in enumerate(model.model.language_model.layers):
            def hook(mod,args,out,lno=lno):
                hidden=out[0] if isinstance(out,tuple) else out
                if hidden.shape[1]>1:
                    traces[lno]=hidden[0,-1].detach().cpu().clone()
            handles.append(layer.register_forward_hook(hook))
        torch.cuda.reset_peak_memory_stats()
        for i in ids:
            traces.clear()
            entry={k:v.cuda() for k,v in data[i].items() if k in ("input_ids","attention_mask","pixel_values","image_grid_thw")}
            gen=model.generate(**entry,max_new_tokens=16,do_sample=False,num_beams=1,eos_token_id=151645,use_cache=True,
                               return_dict_in_generate=True,output_logits=True)
            assert len(traces)==n
            logits=torch.stack([t[0].detach().cpu() for t in gen.logits])
            assert torch.isfinite(logits).all()
            torch.save(dict(ids=gen.sequences[0,entry["input_ids"].shape[1]:].cpu(),logits=logits,prefill_layers=traces,
                            input_hash={k:digest(v) for k,v in entry.items()}),out/f"sample-{i}.pt")
        for hook in handles: hook.remove()
        usage["generation"]=cuda_usage()
        (out/"summary.json").write_text(json.dumps(dict(mode=a.mode,model=str(model_path),samples=ids,usage_mib=usage,
                                 board=torch.cuda.get_device_name(0),infer_source_sha=hashlib.sha256(original_source.encode()).hexdigest(),
                                 scales=str(scales),cmc=str(cmc),mapping=str(mapping),inputs=str(inputs)),indent=2))
    author_main.evaluate=evaluate
    source_path=author/"infer_mas.py"
    original_source=source_path.read_text()
    src=original_source
    if a.mode=="candidate":
        for old,new in (("from quantize.infer_quant import mas_quantize_model","from stream_mas import mas_quantize_model, read_cmc"),
                        ("torch.load(save_low_rank_adapters)","read_cmc(save_low_rank_adapters)")):
            assert src.count(old)==1
            src=src.replace(old,new)
    sys.argv=["infer_mas.py","--model",str(model_path),"--net",("qwen2.5-vl-3b" if small else "qwen2.5-vl-7b"),
              "--mode","infer","--wbits","4","--abits","4","--quantize","--LR","--rank",".2","--quant_cmc","0",
              "--scales_path",str(scales),"--save_low_rank_adapters",str(cmc),"--output_dir",str(out/"loader")]
    os.chdir(author)
    exec(compile(src,str(source_path),"exec"),{"__name__":"__main__","__file__":str(source_path)})


if __name__=="__main__":
    main()
