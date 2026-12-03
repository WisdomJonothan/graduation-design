import argparse
import json
import pdb
import runpy
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import lmms_eval
import torch

from author_eval import ROOT, evaluator, TaskManager
from models import LMMClass as adapter
from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

TASK = "textvqa_val"


class NonFiniteHiddenStates(FloatingPointError):
    pass


def abort_sample():
    raise NonFiniteHiddenStates("Author decoder detected NaN hidden states")


def move_tree(x,device):
    if isinstance(x,torch.Tensor):return x.detach().to(device).clone()
    if isinstance(x,tuple):return tuple(move_tree(v,device) for v in x)
    if isinstance(x,list):return [move_tree(v,device) for v in x]
    if isinstance(x,dict):return {k:move_tree(v,device) for k,v in x.items()}
    return x

def evaluate_clean(model,output):
    from statistics import median
    model.to("cuda").eval()
    block=model.model.language_model.layers[3]
    captured={}
    def store(key,x):
        if isinstance(x,tuple):x=x[0]
        captured[key]=x.detach()[0,-1].cpu().clone()
    def pre(key):
        def h(m,args,kw):store(key,kw["hidden_states"] if "hidden_states" in kw else args[0])
        return h
    def post(key):
        def h(m,args,result):store(key,result)
        return h
    handles=[block.register_forward_pre_hook(pre("input"),with_kwargs=True),
             block.self_attn.register_forward_hook(post("attention")),
             block.post_attention_layernorm.register_forward_pre_hook(pre("after_attention"),with_kwargs=True),
             block.mlp.register_forward_hook(post("mlp")),
             block.register_forward_hook(post("output"))]
    allrows=[]
    for i in range(16):
        folder=output.parent/"native-sdpa"
        payload=torch.load(folder/f"block-input-{i}.pt",map_location="cpu",weights_only=True)
        ref=torch.load(folder/f"raw-{i}.pt",map_location="cpu",weights_only=True)
        assert payload["kwargs"].get("past_key_value") is None
        assert not payload["kwargs"].get("use_cache",False)
        args=move_tree(payload["args"],"cuda");kw=move_tree(payload["kwargs"],"cuda")
        captured.clear()
        with torch.inference_mode():result=block(*args,**kw)
        assert len(captured)==5 and all(torch.isfinite(v).all() for v in captured.values())
        assert torch.equal(captured["input"],ref["vectors"]["3:input"])
        assert torch.equal(captured["input"]+captured["attention"],captured["after_attention"])
        assert torch.equal(captured["after_attention"]+captured["mlp"],captured["output"])
        rows=[]
        for mode,vec in (("clean",captured),("propagated",torch.load(ROOT/"results/decoder-branch-probe/a8cal-a4"/f"raw-{i}.pt",map_location="cpu",weights_only=True)["vectors"])):
            for stage in captured:
                a=vec[stage if mode=="clean" else f"3:{stage}"].float()
                b=ref["vectors"][f"3:{stage}"].float()
                inp=ref["vectors"]["3:input"].float()
                rows.append({"doc_id":i,"mode":mode,"stage":stage,
                    "absolute_rms_error":float((a-b).square().mean().sqrt()),
                    "error_in_reference_input_norm":float((a-b).norm()/inp.norm()),
                    "relative_rmse":float((a-b).norm()/b.norm().clamp_min(1e-12)),
                    "cosine":float(torch.nn.functional.cosine_similarity(a,b,dim=0))})
        (output/f"probe-{i}.json").write_text(json.dumps(rows,indent=2))
        allrows.extend(rows)
        del result,args,kw,payload
        print(f"clean replay {i} complete",flush=True)
    summary={}
    for mode in ("clean","propagated"):
        summary[mode]={}
        for stage in captured:
            rs=[r for r in allrows if r["mode"]==mode and r["stage"]==stage]
            summary[mode][stage]={k:median(r[k] for r in rs) for k in rs[0] if k not in ("mode","stage","doc_id")}
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def evaluate_oproj_cross(model,output):
    import types
    from statistics import median
    from models.modeling_qwen2_5_vl import Qwen2_5_VLSdpaAttention
    model.to("cuda").eval()
    block=model.model.language_model.layers[3]
    if output.name=="native-sdpa":
        block.self_attn.forward=types.MethodType(Qwen2_5_VLSdpaAttention.forward,block.self_attn)
        def linear(self,x,multi_modal_mask=None):
            return torch.nn.functional.linear(x,self.weight,self.bias)
        for m in block.self_attn.modules():
            if isinstance(m,torch.nn.Linear):m.forward=types.MethodType(linear,m)
    projection=block.self_attn.o_proj
    capture={}
    def pre(m,args,kw):
        capture["z"]=args[0].detach().clone()
        capture["mask"]=args[1] if len(args)>1 else kw.get("multi_modal_mask")
    def post(m,args,result):capture["out"]=result.detach().clone()
    projection.register_forward_pre_hook(pre,with_kwargs=True)
    projection.register_forward_hook(post)
    rows=[]
    for i in range(16):
        src=ROOT/"results/block3-clean-replay/native-sdpa"
        payload=torch.load(src/f"block-input-{i}.pt",map_location="cpu",weights_only=True)
        args=move_tree(payload["args"],"cuda");kw=move_tree(payload["kwargs"],"cuda")
        assert kw.get("past_key_value") is None and not kw.get("use_cache",False)
        with torch.inference_mode():result=block(*args,**kw)
        z=capture["z"]; masks=capture["mask"]; original_out=capture["out"]
        if output.name=="native-sdpa":
            torch.save(move_tree({"z":z,"mask":masks,"out":original_out},"cpu"),output/f"reference-{i}.pt")
        else:
            ref=move_tree(torch.load(ROOT/"results/block3-qkv-cross/native-sdpa"/f"reference-{i}.pt",map_location="cpu",weights_only=True),"cuda")
            assert torch.equal(masks[1],ref["mask"][1]) and torch.equal(masks[2],ref["mask"][2])
            with torch.inference_mode():
                fp_ref=torch.nn.functional.linear(ref["z"],projection.weight,projection.bias)
                fp_q=torch.nn.functional.linear(z,projection.weight,projection.bias)
                q_ref=projection.forward_mas_infer(ref["z"],ref["mask"])
                q_q=projection.forward_mas_infer(z,masks)
            assert torch.equal(fp_ref,ref["out"]) and torch.equal(q_q,original_out)
            base=ref["out"][0,-1].float()
            inputnorm=args[0][0,-1].float().norm() if args else kw["hidden_states"][0,-1].float().norm()
            local=[]
            for label,value in (("float_on_reference",fp_ref),("float_on_quant_upstream",fp_q),("quant_on_reference",q_ref),("quant_on_quant_upstream",q_q)):
                a=value[0,-1].float()
                r={"doc_id":i,"case":label,"relative_rmse":float((a-base).norm()/base.norm().clamp_min(1e-12)),
                   "error_in_block_input_norm":float((a-base).norm()/inputnorm),
                   "absolute_rms_error":float((a-base).square().mean().sqrt()),
                   "cosine":float(torch.nn.functional.cosine_similarity(a,base,dim=0))}
                rows.append(r);local.append(r)
            zq=z[0,-1].float();zr=ref["z"][0,-1].float()
            (output/f"probe-{i}.json").write_text(json.dumps({"cases":local,"preprojection_relative_rmse":float((zq-zr).norm()/zr.norm().clamp_min(1e-12))},indent=2))
            del ref,fp_ref,fp_q,q_ref,q_q
        del result,args,kw,payload
        print(f"{output.name} cross {i} complete",flush=True)
    if rows:
        summary={}
        for label in ("float_on_reference","float_on_quant_upstream","quant_on_reference","quant_on_quant_upstream"):
            rs=[r for r in rows if r["case"]==label]
            summary[label]={k:median(r[k] for r in rs) for k in rs[0] if k not in ("case","doc_id")}
        (output/"summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2),flush=True)


def evaluate_qkv_cross(model,output):
    import types
    from statistics import median
    from models.modeling_qwen2_5_vl import Qwen2_5_VLSdpaAttention,apply_multimodal_rotary_pos_emb,repeat_kv
    model.to("cuda").eval()
    block=model.model.language_model.layers[3]
    attn=block.self_attn
    if output.name=="native-sdpa":
        attn.forward=types.MethodType(Qwen2_5_VLSdpaAttention.forward,attn)
        def linear(self,x,multi_modal_mask=None):
            return torch.nn.functional.linear(x,self.weight,self.bias)
        for m in attn.modules():
            if isinstance(m,torch.nn.Linear):m.forward=types.MethodType(linear,m)
    capture={}
    def post(key):
        def hook(m,args,result):capture[key]=result.detach().clone()
        return hook
    def preq(m,args):capture["normalized_input"]=args[0].detach().clone()
    def prez(m,args):capture["z"]=args[0].detach().clone()
    attn.q_proj.register_forward_pre_hook(preq)
    for key in ("q","k","v"):getattr(attn,key+"_proj").register_forward_hook(post(key))
    attn.o_proj.register_forward_pre_hook(prez)
    attn.o_proj.register_forward_hook(post("out"))
    rows=[]
    for i in range(16):
        payload=torch.load(ROOT/"results/block3-clean-replay/native-sdpa"/f"block-input-{i}.pt",map_location="cpu",weights_only=True)
        args=move_tree(payload["args"],"cuda");kw=move_tree(payload["kwargs"],"cuda")
        assert kw.get("past_key_value") is None and not kw.get("use_cache",False)
        assert not kw.get("output_attentions",False)
        with torch.inference_mode():result=block(*args,**kw)
        if output.name=="native-sdpa":
            torch.save(move_tree(capture,"cpu"),output/f"reference-{i}.pt")
        else:
            ref=move_tree(torch.load(ROOT/"results/block3-qkv-cross/native-sdpa"/f"reference-{i}.pt",map_location="cpu",weights_only=True),"cuda")
            original_norm=capture["normalized_input"].clone()
            original_z=capture["z"].clone()
            assert not block.input_layernorm.use_temporary_parameter
            assert block.input_layernorm.bias is None
            assert block.input_layernorm.variance_epsilon==model.model.language_model.config.rms_norm_eps
            from safetensors import safe_open
            weight_key="model.layers.3.input_layernorm.weight"
            index=json.loads((ROOT/"models/Qwen2.5-VL-3B-Instruct/model.safetensors.index.json").read_text())
            with safe_open(ROOT/"models/Qwen2.5-VL-3B-Instruct"/index["weight_map"][weight_key],framework="pt",device="cpu") as f:
                assert torch.equal(block.input_layernorm.weight.cpu(),f.get_tensor(weight_key))
            norm_error=float((original_norm.float()-ref["normalized_input"].float()).norm()/ref["normalized_input"].float().norm())
            callkw={k:v for k,v in kw.items() if k!="hidden_states"}
            with torch.inference_mode(): common_result=attn(hidden_states=ref["normalized_input"],**callkw)
            assert torch.equal(ref["normalized_input"],capture["normalized_input"])
            for key in ("q","k","v"):
                projection=getattr(attn,key+"_proj")
                with torch.inference_mode():
                    expected=torch.nn.functional.linear(ref["normalized_input"],projection.weight,projection.bias)
                assert torch.equal(expected,ref[key])
            ln_z_change=float((capture["z"][0,-1].float()-original_z[0,-1].float()).norm()/ref["z"][0,-1].float().norm())
            bsz,length,_=ref["q"].shape
            def prepare(data):
                q=data["q"].view(bsz,length,-1,attn.head_dim).transpose(1,2)
                k=data["k"].view(bsz,length,-1,attn.head_dim).transpose(1,2)
                v=data["v"].view(bsz,length,-1,attn.head_dim).transpose(1,2)
                cos,sin=kw["position_embeddings"]
                q,k=apply_multimodal_rotary_pos_emb(q,k,cos,sin,attn.rope_scaling["mrope_section"])
                return q,repeat_kv(k,attn.num_key_value_groups),repeat_kv(v,attn.num_key_value_groups)
            qr,kr,vr=prepare(ref);qq,kq,vq=prepare(capture)
            mask=kw.get("attention_mask")
            if mask is not None:
                mask=mask[:,:,:,:kr.shape[-2]]
                qr,kr,vr,qq,kq,vq=[x.contiguous() for x in (qr,kr,vr,qq,kq,vq)]
            groups=[("reference",qr,kr,vr),("quant_qk_reference_v",qq,kq,vr),
                    ("reference_qk_quant_v",qr,kr,vq),("quant_qkv",qq,kq,vq)]
            base=ref["out"][0,-1].float()
            blockinp=args[0] if args else kw["hidden_states"]
            denom=blockinp[0,-1].float().norm()
            local=[]
            with torch.inference_mode():
                for name,q,k,v in groups:
                    z=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,is_causal=(mask is None and length>1))
                    z=z.transpose(1,2).contiguous().view(bsz,length,-1)
                    if name=="reference":assert torch.equal(z,ref["z"])
                    if name=="quant_qkv":assert torch.equal(z,capture["z"])
                    w=attn.o_proj.weight
                    y=torch.nn.functional.linear(z,w,attn.o_proj.bias)
                    if name=="reference":assert torch.equal(y,ref["out"])
                    a=y[0,-1].float()
                    r={"doc_id":i,"case":name,"relative_rmse":float((a-base).norm()/base.norm()),
                       "error_in_block_input_norm":float((a-base).norm()/denom),
                       "absolute_rms_error":float((a-base).square().mean().sqrt()),
                       "cosine":float(torch.nn.functional.cosine_similarity(a,base,dim=0))}
                    rows.append(r);local.append(r)
            (output/f"probe-{i}.json").write_text(json.dumps({"cases":local,"normalized_input_equal":True,"sdpa_anchors_exact":True,"norm_weight_eps_verified":True,"original_norm_relative_error":norm_error,"norm_only_z_change_in_reference_z_norm":ln_z_change},indent=2))
            del ref,qr,kr,vr,qq,kq,vq,z,y
        del result,args,kw,payload
        print(f"{output.name} QKV cross {i} complete",flush=True)
    if rows:
        summary={}
        for name in ("reference","quant_qk_reference_v","reference_qk_quant_v","quant_qkv"):
            rs=[r for r in rows if r["case"]==name]
            summary[name]={k:median(r[k] for r in rs) for k in rs[0] if k not in ("case","doc_id")}
        (output/"summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2),flush=True)


def evaluate_k_decomposition(model,output):
    from statistics import median
    from models.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb,repeat_kv
    model.to("cuda").eval()
    attn=model.model.language_model.layers[3].self_attn
    module=attn.k_proj
    artifact=torch.load(ROOT/"results/w4a8-work/cmc-rank02.pt",map_location="cpu",weights_only=True,mmap=True)["vision"]["model.language_model.layers.3.self_attn.k_proj"]
    assert artifact["rank"]==51 and module.Lv.shape==(2048,51) and module.Rv.shape==(51,256)
    assert torch.equal(module.Lv.cpu(),artifact["L"].to(module.Lv.dtype))
    assert torch.equal(module.Rv.cpu(),artifact["R"].to(module.Rv.dtype))
    with torch.inference_mode():
        assert torch.equal(module.q_weight,module.weight_quantizer((module.weight*module.text_smooth_scale).to(torch.bfloat16)))
    (output/"cmc_audit.json").write_text(json.dumps({"rank":51,"L_shape":list(module.Lv.shape),"R_shape":list(module.Rv.shape),"runtime_dtype":str(module.Lv.dtype),"artifact_dtype":str(artifact["L"].dtype),"loaded_matches_artifact":True,"q_weight_recomputed_exact":True,"bias_present":module.bias is not None},indent=2))
    rows=[]
    for i in range(16):
        ref=move_tree(torch.load(ROOT/"results/block3-qkv-cross/native-sdpa"/f"reference-{i}.pt",map_location="cpu",weights_only=True),"cuda")
        payload=move_tree(torch.load(ROOT/"results/block3-clean-replay/native-sdpa"/f"block-input-{i}.pt",map_location="cpu",weights_only=True),"cuda")
        ids=torch.load(ROOT/"results/block3-clean-replay/native-sdpa"/f"raw-{i}.pt",map_location="cpu",weights_only=True)["input_ids"][0].to("cuda")
        image=ids==model.config.image_token_id
        masks=payload["kwargs"]["multi_modal_mask"]
        x=ref["normalized_input"];n=x.shape[1]
        with torch.inference_mode():
            assert torch.equal(torch.nn.functional.linear(x,module.weight,module.bias),ref["k"])
            actual=module(x,masks)
            z=torch.where(masks[1],x,torch.zeros_like(x))/module.vision_smooth_scale
            qz=module.act_quantizer(z)
            bias=module.bias if module.bias is not None else 0.
            main=torch.nn.functional.linear(qz,module.q_weight,None)+bias
            cmc=(z@module.Lv)@module.Rv
            actual_formula=main+cmc
            assert torch.equal(actual_formula[0,image],actual[0,image])
            main_no_a=torch.nn.functional.linear(z,module.q_weight,None)+bias
            no_a=main_no_a+cmc
            old=module.act_quantizer.n_bits
            module.act_quantizer.change_n_bits(16)
            try:actual_no_a=module(x,masks)
            finally:module.act_quantizer.change_n_bits(old)
            assert torch.equal(no_a[0,image],actual_no_a[0,image])
            delta=(module.weight*module.vision_smooth_scale)-module.q_weight
            dense=torch.nn.functional.linear(z,delta,None)
            q_cmc=(qz@module.Lv)@module.Rv
            q_dense=torch.nn.functional.linear(qz,delta,None)
            cases=[("reference",ref["k"]),("main_only",main),("main_plus_cmc",actual_formula),
                   ("no_activation_quant_plus_cmc",no_a),("main_plus_dense_delta",main+dense),
                   ("no_activation_quant_plus_dense_delta",main_no_a+dense),
                   ("quantized_input_cmc",main+q_cmc),("quantized_input_dense_delta",main+q_dense)]
            qr=ref["q"].view(1,n,-1,attn.head_dim).transpose(1,2)
            vr=repeat_kv(ref["v"].view(1,n,-1,attn.head_dim).transpose(1,2),attn.num_key_value_groups)
            cos,sin=payload["kwargs"]["position_embeddings"]
            mask=payload["kwargs"].get("attention_mask")
            if mask is not None:mask=mask[:,:,:,:n]
            ref_logits=None;local=[]
            for name,value in cases:
                key=torch.where(image.view(1,n,1),value,ref["k"])
                kr=key.view(1,n,-1,attn.head_dim).transpose(1,2)
                q,k=apply_multimodal_rotary_pos_emb(qr,kr,cos,sin,attn.rope_scaling["mrope_section"])
                k=repeat_kv(k,attn.num_key_value_groups);v=vr
                if mask is not None:q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
                out=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,is_causal=(mask is None and n>1))
                out=out.transpose(1,2).contiguous().view(1,n,-1)
                y=torch.nn.functional.linear(out,attn.o_proj.weight,attn.o_proj.bias)
                if name=="reference":assert torch.equal(y,ref["out"])
                logits=(q[:,:,-1:,:].float()@k.float().transpose(-2,-1))/(attn.head_dim**.5)
                if mask is not None:
                    lastmask=mask[:,:,-1:,:]
                    logits=logits.masked_fill(~lastmask,float("-inf")) if lastmask.dtype==torch.bool else logits+lastmask.float()
                if ref_logits is None:ref_logits=logits.clone()
                a=value[0,image].float();b=ref["k"][0,image].float()
                dy=y[0,-1].float()-ref["out"][0,-1].float()
                dl=(logits-ref_logits)[0,:,0,image]
                row={"doc_id":i,"case":name,"k_relative_rmse":float((a-b).norm()/b.norm()),
                  "k_cosine":float(torch.nn.functional.cosine_similarity(a,b,dim=-1).mean()),
                  "attention_output_relative_rmse":float(dy.norm()/ref["out"][0,-1].float().norm()),
                  "image_logit_mean_error":float(dl.mean()),"image_logit_rms_error":float(dl.square().mean().sqrt()),
                  "image_attention_mass":float(logits.softmax(-1)[0,:,0,image].sum(-1).mean())}
                rows.append(row);local.append(row)
            e=qz.float()-z.float()
            error_terms={}
            for label,tensor in (("through_text_weight",torch.nn.functional.linear(e,module.q_weight.float(),None)),
                                 ("through_vision_weight",torch.nn.functional.linear(e,module.weight.float()*module.vision_smooth_scale.float(),None)),
                                 ("through_lowrank",(e@module.Lv.float())@module.Rv.float())):
                kerr=tensor.view(1,n,-1,attn.head_dim).transpose(1,2)
                _,kerr=apply_multimodal_rotary_pos_emb(qr,kerr,cos,sin,attn.rope_scaling["mrope_section"])
                kerr=repeat_kv(kerr,attn.num_key_value_groups)
                shift=(q[:,:,-1:,:].float()@kerr.float().transpose(-2,-1))/(attn.head_dim**.5)
                selected=shift[0,:,0,image]
                error_terms[label]={"image_K_rms":float(tensor[0,image].square().mean().sqrt()),
                    "image_logit_mean":float(selected.mean()),"image_logit_rms":float(selected.square().mean().sqrt())}
        (output/f"probe-{i}.json").write_text(json.dumps({"cases":local,"FP32_error_term_diagnostics":error_terms,
          "activation_zero_fraction":float((qz[0,image]==0).float().mean()),
          "actual_formula_exact":True,"a16_formula_exact":True},indent=2))
        print(f"K decomposition {i} complete",flush=True)
    summary={}
    for case,_ in cases:
        rs=[r for r in rows if r["case"]==case]
        summary[case]={k:median(r[k] for r in rs) for k in rs[0] if k not in ("doc_id","case")}
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


def evaluate_logit_bias(model,output):
    from statistics import median
    from models.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb,repeat_kv
    model.to("cuda").eval()
    attn=model.model.language_model.layers[3].self_attn;m=attn.k_proj
    records=[]
    for i in range(16):
        ref=move_tree(torch.load(ROOT/"results/block3-qkv-cross/native-sdpa"/f"reference-{i}.pt",map_location="cpu",weights_only=True),"cuda")
        kw=move_tree(torch.load(ROOT/"results/block3-clean-replay/native-sdpa"/f"block-input-{i}.pt",map_location="cpu",weights_only=True)["kwargs"],"cuda")
        ids=torch.load(ROOT/"results/block3-clean-replay/native-sdpa"/f"raw-{i}.pt",map_location="cpu",weights_only=True)["input_ids"][0].to("cuda")
        image=ids==model.config.image_token_id;x=ref["normalized_input"];n=x.shape[1]
        assert kw.get("attention_mask") is None
        with torch.inference_mode():
            actual=m(x,kw["multi_modal_mask"])
            z=torch.where(kw["multi_modal_mask"][1],x,torch.zeros_like(x))/m.vision_smooth_scale
            qz=m.act_quantizer(z);e=qz.float()-z.float()
            key=torch.where(image.view(1,n,1),actual,ref["k"])
            qr=ref["q"].view(1,n,-1,attn.head_dim).transpose(1,2)
            cos,sin=kw["position_embeddings"]
            q,kref=apply_multimodal_rotary_pos_emb(qr,ref["k"].view(1,n,-1,attn.head_dim).transpose(1,2),cos,sin,attn.rope_scaling["mrope_section"])
            _,kactual=apply_multimodal_rotary_pos_emb(qr,key.view(1,n,-1,attn.head_dim).transpose(1,2),cos,sin,attn.rope_scaling["mrope_section"])
            kref,kactual=[repeat_kv(t,attn.num_key_value_groups) for t in (kref,kactual)]
            v=repeat_kv(ref["v"].view(1,n,-1,attn.head_dim).transpose(1,2),attn.num_key_value_groups).float()
            def score(k):return (q[:,:,-1:,:].float()@k.float().transpose(-2,-1))/(attn.head_dim**.5)
            sr,sa=score(kref),score(kactual)
            delta=sa-sr;means=delta[:,:,:,image].mean(-1,keepdim=True)
            corrected=sa.clone();corrected[:,:,:,image]-=means
            def output_of(s):
                h=(s.softmax(-1)@v).transpose(1,2).contiguous().view(1,1,-1)
                return torch.nn.functional.linear(h,attn.o_proj.weight.float(),attn.o_proj.bias.float() if attn.o_proj.bias is not None else None)[0,0]
            yr=output_of(sr);local=[]
            for name,s in (("reference_fp32",sr),("actual_fp32",sa),("oracle_image_mean_removed_fp32",corrected)):
                y=output_of(s);p=s.softmax(-1)
                r={"doc_id":i,"case":name,"attention_output_relative_rmse":float((y-yr).norm()/yr.norm()),
                   "image_attention_mass":float(p[0,:,0,image].sum(-1).mean()),
                   "cosine":float(torch.nn.functional.cosine_similarity(y,yr,dim=0))}
                records.append(r);local.append(r)
            zeromask=(qz==0)&(z!=0)
            components={}
            for name,err in (("all_activation_error",e),("rounded_to_zero",torch.where(zeromask,e,torch.zeros_like(e))),
                             ("other_rounding",torch.where(zeromask,torch.zeros_like(e),e))):
                ek=torch.nn.functional.linear(err,m.q_weight.float(),None)
                _,ker=apply_multimodal_rotary_pos_emb(qr,ek.view(1,n,-1,attn.head_dim).transpose(1,2),cos,sin,attn.rope_scaling["mrope_section"])
                dl=score(repeat_kv(ker,attn.num_key_value_groups))[:,:,:,image]
                components[name]={"logit_mean":float(dl.mean()),"logit_rms":float(dl.square().mean().sqrt())}
        with torch.inference_mode(False), torch.enable_grad():
            ev=e.detach().clone().requires_grad_(True)
            ek=torch.nn.functional.linear(ev,m.q_weight.detach().clone().float(),None)
            _,ke=apply_multimodal_rotary_pos_emb(qr.detach().clone(),ek.view(1,n,-1,attn.head_dim).transpose(1,2),cos.detach().clone(),sin.detach().clone(),attn.rope_scaling["mrope_section"])
            gkeys=repeat_kv(ke,attn.num_key_value_groups)
            objective=((q.detach().clone()[:,:,-1:,:].float()@gkeys.float().transpose(-2,-1))/(attn.head_dim**.5))[:,:,:,image.detach().clone()].mean()
            grad=torch.autograd.grad(objective,ev)[0]
            contribution=(ev.detach()*grad).sum((0,1))
            assert abs(float(contribution.sum())-components["all_activation_error"]["logit_mean"])<1e-4
        top=contribution.abs().topk(20).indices
        report={"cases":local,"activation_error_components_fp32":components,
          "image_logit_mean_per_head":means.flatten().tolist(),
          "image_logit_centered_rms":float((delta[:,:,:,image]-means).square().mean().sqrt()),
          "fp32_reference_vs_bf16_sdpa_relative_rmse":float((yr-ref["out"][0,-1].float()).norm()/ref["out"][0,-1].float().norm()),
          "top20_absolute_contribution_channels":[{"channel":int(c),"signed_mean_logit_contribution":float(contribution[c])} for c in top],
          "top20_abs_contribution_share":float(contribution[top].abs().sum()/contribution.abs().sum()),
          "channel_signed_contributions":contribution.tolist()}
        (output/f"probe-{i}.json").write_text(json.dumps(report,indent=2))
        print(f"logit bias {i} complete",flush=True)
    summary={}
    for name in ("reference_fp32","actual_fp32","oracle_image_mean_removed_fp32"):
        rs=[r for r in records if r["case"]==name]
        summary[name]={k:median(r[k] for r in rs) for k in rs[0] if k not in ("case","doc_id")}
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


def install_prefill_probe(model, output, context):
    import hashlib
    import types
    from models.modeling_qwen2_5_vl import Qwen2_5_VLSdpaAttention
    model.to("cuda").eval()
    if output.name == "native-sdpa":
        def float_linear(self, x, multi_modal_mask=None):
            return torch.nn.functional.linear(x, self.weight, self.bias)
        for block in model.model.language_model.layers:
            block.self_attn.forward=types.MethodType(Qwen2_5_VLSdpaAttention.forward,block.self_attn)
            for module in block.self_attn.modules():
                if isinstance(module,torch.nn.Linear):
                    module.forward=types.MethodType(float_linear,module)
    def save_input(m,args,kw):
        torch.save({"args":move_tree(args,"cpu"),"kwargs":move_tree(kw,"cpu")},
                   output/f"block-input-{context['doc_id']}.pt")
    model.model.language_model.layers[3].register_forward_pre_hook(save_input,with_kwargs=True)
    captured={}
    handles=[]
    def store(key,x):
        if isinstance(x,tuple): x=x[0]
        captured[key]=x.detach()[0,context["lastpos"]].cpu().clone()
    def pre(key):
        def hook(module,args,kw):
            x=kw["hidden_states"] if "hidden_states" in kw else args[0]
            store(key,x)
        return hook
    def post(key):
        def hook(module,args,result): store(key,result)
        return hook
    for layer,block in enumerate(model.model.language_model.layers):
        handles.append(block.register_forward_hook(post(f"{layer}:output")))
        if layer in (2,3,4):
            handles.append(block.register_forward_pre_hook(pre(f"{layer}:input"),with_kwargs=True))
            handles.append(block.self_attn.register_forward_hook(post(f"{layer}:attention")))
            handles.append(block.post_attention_layernorm.register_forward_pre_hook(pre(f"{layer}:after_attention"),with_kwargs=True))
            handles.append(block.mlp.register_forward_hook(post(f"{layer}:mlp")))
    def prefill(**kwargs):
        doc_id=context["doc_id"]
        inputs={k:v for k,v in kwargs.items() if k in ("input_ids","attention_mask","pixel_values","image_grid_thw","pixel_values_videos","video_grid_thw","second_per_grid_ts")}
        context["lastpos"]=int(inputs["attention_mask"][0].nonzero()[-1])
        assert context["lastpos"]==inputs["input_ids"].shape[1]-1
        captured.clear()
        with torch.inference_mode(): result=model(**inputs,use_cache=False)
        logits=result.logits[0,context["lastpos"]].float().cpu()
        ids=inputs["input_ids"].detach().cpu()
        assert len(captured)==48
        assert torch.isfinite(logits).all() and all(torch.isfinite(v).all() for v in captured.values())
        raw={"input_ids":ids,"vectors":dict(captured),"logits":logits}
        torch.save(raw,output/f"raw-{doc_id}.pt")
        report={"doc_id":doc_id,"lastpos":context["lastpos"],"variant":output.name,
          "input_sha256":hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
          "pixel_values_sha256":hashlib.sha256(inputs["pixel_values"].detach().float().cpu().numpy().tobytes()).hexdigest(),
          "vision_attention":"unchanged FA2","decoder_attention":"FA2" if output.name=="native-fa2" else "SDPA",
          "norms":{k:float(v.float().norm()) for k,v in captured.items()},
          "first_token":int(logits.argmax()),"prefill_only":True}
        prior=ROOT/"results/answer-position/bf16-prefill"/f"probe-{doc_id}.json"
        old=json.loads(prior.read_text())
        assert report["input_sha256"]==old["input_sha256"] and report["pixel_values_sha256"]==old["pixel_values_sha256"]
        (output/f"probe-{doc_id}.json").write_text(json.dumps(report,indent=2))
        return torch.cat([inputs["input_ids"],logits.argmax().reshape(1,1).to(inputs["input_ids"].device)],dim=1)
    model.generate=prefill


def evaluate_model(model_path, model, output, limit):
    return evaluate_logit_bias(model, output)
    if output.name == "a8cal-a4":
        return evaluate_clean(model,output)
    context = {}
    install_prefill_probe(model, output, context)
    original = adapter.LMMClass.generate_until
    progress = adapter.tqdm

    def quiet_progress(*args, **kwargs):
        kwargs["disable"] = True
        return progress(*args, **kwargs)

    def generate_until(self, requests):
        responses = []
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions:
            with (output / "failures.jsonl").open("x", encoding="utf-8") as failures:
                for number, request in enumerate(requests, 1):
                    _, _, _, doc_id, _, _ = request.args
                    context["doc_id"] = int(doc_id)
                    failure = None
                    try:
                        response, = original(self, [request])
                    except (NonFiniteHiddenStates, torch.OutOfMemoryError) as error:
                        failure = {"doc_id": doc_id, "error": type(error).__name__, "detail": str(error)}
                        response = ""
                    if failure:
                        failures.write(json.dumps(failure) + "\n")
                        failures.flush()
                        if failure["error"] == "OutOfMemoryError":
                            torch.cuda.empty_cache()
                    predictions.write(json.dumps({"doc_id": doc_id, "prediction": response, "failure": failure},
                                                 ensure_ascii=False) + "\n")
                    predictions.flush()
                    responses.append(response)
                    if number % 25 == 0:
                        print(f"TextVQA evaluated {number}/{len(requests)}", flush=True)
        return responses

    adapter.LMMClass.generate_until = generate_until
    adapter.tqdm = quiet_progress
    pdb.set_trace = abort_sample

    source = Path(lmms_eval.__file__).resolve().parent / "tasks" / "textvqa"
    files = sorted((ROOT / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
    if len(files) != 3:
        raise RuntimeError("Expected all three TextVQA validation shards")
    wrapper = adapter.LMMClass(str(model_path), model)
    dtype = str(wrapper.model.dtype)
    attention = wrapper.model.config._attn_implementation
    if dtype != "torch.bfloat16" or attention != "flash_attention_2":
        raise RuntimeError(f"Unexpected TextVQA model configuration: {dtype}, {attention}")
    with TemporaryDirectory(dir=output) as directory:
        tasks = Path(directory)
        template = "_default_template_textvqa_yaml"
        yaml = (source / template).read_text()
        dataset_path = "dataset_path: lmms-lab/textvqa"
        assert dataset_path in yaml
        local = "dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    validation: "
        local += json.dumps([str(file) for file in files])
        (tasks / template).write_text(yaml.replace(dataset_path, local, 1))
        for name in ("textvqa_val.yaml", "utils.py"):
            shutil.copyfile(source / name, tasks / name)
        result = evaluator.simple_evaluate(
            model=wrapper, tasks=[TASK], num_fewshot=0, batch_size=1, limit=limit,
            gen_kwargs="max_new_tokens=1", log_samples=True,
            task_manager=TaskManager(include_path=str(tasks), include_defaults=False),
            cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
        )
    result["diagnostic_scope"] = "Prefill-only diagnostic; one-token exact-match scores are not task accuracy."
    samples = result.pop("samples")
    assert len(samples[TASK]) == (limit or 5000)
    result["execution"] = {"dtype": dtype, "attention": attention, "model": str(model_path),
                           "dataset_revision": "9c0699cd19768ac5ab97568f6b3cbac4c0062884"}
    for name, value in (("samples", samples), ("summary", result)):
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    print(result["results"], flush=True)
    return result


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("native-fa2", "native-sdpa", "a8cal-a4"), required=True)
    parser.add_argument("--limit", type=int)
    args, author_args = parser.parse_known_args()
    output = ROOT / "results/block3-logit-bias-retry" / args.variant
    output.mkdir(parents=True, exist_ok=False)
    if args.variant.startswith("native-"):
        path = ROOT / "models/Qwen2.5-VL-3B-Instruct"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="flash_attention_2", local_files_only=True,
        ).eval()
        evaluate_model(path, model, output, args.limit)
    else:
        import sys
        import main

        def evaluate(llm, config, logger):
            return evaluate_model(config.model, llm.model, output, args.limit)

        main.evaluate = evaluate
        sys.argv[1:] = author_args
        runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")


if __name__ == "__main__":
    run()

