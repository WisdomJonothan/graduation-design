"""Apply a frozen 3B candidate to a different, registered TextVQA manifest."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import types

ROOT=Path.home()/"masquant-repro"
sys.path[:0]=[str(ROOT),str(ROOT/"author/masquant")]

def main():
    parser=argparse.ArgumentParser()
    grouped = ["calA8-"+v for v in ("per-token","group64","shared","modal")]
    parser.add_argument("--method",choices=["native","shared","split","rtn","rtn-rotation","rtn-global","rotate-calA4","rotate-calA8","rotate-calA4-bound7",*grouped],required=True)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--task",choices=["textvqa","ocrbench","scienceqa"],default="textvqa")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    plan=args.plan.resolve()
    output=args.output.resolve()
    ids=json.loads(plan.read_text())["original_doc_ids"]
    assert ids==sorted(set(ids)) and 0<=ids[0]<=ids[-1]<5000
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.update(DECODE_CACHE="1",EOS_BIAS="0",inference_mode="split_scales",ROT_BUILD_DEVICE="cpu",STUDY_QUESTION_PLAN=str(plan))
    import textvqa_by_manifest
    def evaluate(path,model,unused_output,unused_limit):
        output.mkdir(exist_ok=True)
        (output/"evaluation-plan.json").write_bytes(plan.read_bytes())
        if args.task=="ocrbench":
            from ocr_full_candidate import evaluate_model
            assert ids==list(range(1000))
            return evaluate_model(path,model,output)
        if args.task=="scienceqa":
            from scienceqa_full_eval import evaluate_model
            assert ids==list(range(4241))
            os.environ["SCIENCEQA_RUN_ID"]=args.method+"-20261201"
            return evaluate_model(path,model,output,subset="all")
        return textvqa_by_manifest.evaluate_model(path,model,output,len(ids))
    facade=types.ModuleType("clip_holdout_eval")
    facade.evaluate_model=evaluate
    sys.modules["clip_holdout_eval"]=facade
    fast_per_token = args.method=="calA8-per-token" and os.environ.get("VERIFY_DECODE_FAST")=="1"
    if args.method in grouped and not fast_per_token:
        variant=args.method.removeprefix("calA8-")
        mapping="/homeB/wujiaheng/masquant-group64-20261201/mapping.pt"
        sys.argv=["run_group_a4.py","evaluate","--variant",variant,"--mapping",mapping,"--output",str(output)]
        runpy.run_path(str(ROOT/sys.argv[0]),run_name="__main__")
        return
    if args.method.startswith("rtn"):
        if args.method=="rtn-global":
            os.environ.update(EVAL_MODULE="clip_holdout_eval",EVAL_LIMIT=str(len(ids)))
            sys.argv=["rtn_global_eval.py","--output",str(output)]
        else:
            sys.argv=["rtn_rotation_eval.py","--variant",args.method,"--output",str(output)]
        runpy.run_path(str(ROOT/sys.argv[0]),run_name="__main__")
        return
    bits=8 if args.method=="rotate-calA8" or fast_per_token else 4
    checkpoint=ROOT/f"results/w4a{bits}-work"
    scales,=list((checkpoint/"training").rglob("mas_parameters.pth"))
    if args.method=="rotate-calA4-bound7":
        work=Path("/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201")
        script=work/"rotation_bounded.py"
        sys.path.insert(0,str(work))
        sys.argv=[str(script),"eval","--root",str(ROOT),"--scales",str(work/"mas_parameters.pth"),
                  "--white",str(checkpoint/"white-matrix.pt"),"--work",str(work),"--output",str(output)]
        runpy.run_path(str(script),run_name="__main__")
        return
    if args.method.startswith("rotate-"):
        white=checkpoint/"white-matrix.pt" if bits==4 else ROOT/f"author/masquant/white_matrix/white_matrix_{scales.parent.name}_vision-audio-only.pt"
        work=Path(f"/homeB/wujiaheng/masquant-rotation-calA{bits}-20261201")
        sys.argv=["rotation_joint.py","eval","--root",str(ROOT),"--scales",str(scales),"--white",str(white),"--work",str(work),"--output",str(output)]
        runpy.run_path(str(ROOT/"rotation_joint.py"),run_name="__main__")
        return
    import main as author
    from a4_clip_study import install
    from quantize.int_linear import QuantLinear
    def callback(llm,config,logger):
        modules=[(n,m) for n,m in llm.model.named_modules() if isinstance(m,QuantLinear)]
        assert len(modules)==252 and sum(m.Lv is not None for n,m in modules)==216
        assert all(m.act_quantizer.n_bits==m.weight_quantizer.n_bits==4 for n,m in modules)
        if os.environ.get("VERIFY_DECODE_FAST")=="1":
            import torch
            from decode_fast import install as install_fast, validate
            model=llm.model.to("cuda").eval()
            calibration=ROOT/"results/w4a4-clip-20261201/calibration.json"
            quant_group="native" if fast_per_token else args.method
            state=install_fast(model,quant_group,calibration)
            state["group"]=quant_group
            cache=ROOT/"author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
            data=torch.load(cache,map_location="cpu",weights_only=False)
            examples=[e for e in data if "pixel_values" in e][:2]
            result=validate(model,state,examples,output.parent/(output.name+"-decode-check"))
            print("Verified decode optimization active:",result["passed"],flush=True)
        elif args.method!="native":
            install(modules,args.method)
        return evaluate(config.model,llm.model,None,None)
    author.evaluate=callback
    os.chdir(ROOT/"author/masquant")
    sys.argv=["infer_mas.py","--model",str(ROOT/"models/Qwen2.5-VL-3B-Instruct"),"--net","qwen2.5-vl-3b","--mode","infer",
              "--wbits","4","--abits","4","--quantize","--LR","--rank","0.2","--quant_cmc","0","--seed","2",
              "--scales_path",str(scales),"--save_low_rank_adapters",str(checkpoint/"cmc-rank02.pt"),"--output_dir",str(output.parent/(output.name+"-loader"))]
    runpy.run_path(str(ROOT/"author/masquant/infer_mas.py"),run_name="__main__")

if __name__=="__main__":
    main()
