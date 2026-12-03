"""Original W4A8 block-0 initialization, eight examples, gradients only; no training."""
import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

MAIN_SHA = 'fa1dbad3ea740377628013b3771bf96fab08b9cc3bf371cfc30920cf61daad76'
MAS_SHA = '386371217c24fb2d77090306a5ba9c15a573219ed4258c5fb77661f705abe075'
CACHE_SHA = 'ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e'
MODEL = 'Qwen2.5-VL-3B-Instruct'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(4<<20), b''): h.update(b)
    return h.hexdigest()


def instrument(source):
    start = '    logger.info("Starting ...")'
    anchor = '            # create optimizer'
    assert source.count(start) == source.count(anchor) == 1
    source = source.replace(start, start + '\n    assert len(dataloader) == args.nsamples == 128\n    assert args.wbits == 4 and args.abits == 8 and args.resume is None\n    assert grad_info is None and args.batch_size == 1 and args.wd == 0\n    dataloader = dataloader[:8]\n    args.nsamples = 8\n')
    source = source.replace(anchor, '            assert i == 0\n            _normalization_probe(locals())\n            raise _DiagnosticComplete()\n\n' + anchor)
    ast.parse(source)
    return source


class DiagnosticComplete(Exception):
    pass


def run_probe(state, stage, provenance):
    import torch
    q = state['qlayer']; args = state['args']; torch.set_num_threads(4)
    from quantize.utils import let_parameters, truncate_scale
    selected = list(let_parameters(q, state['use_shift']))
    ids = {id(p) for p in selected}
    named = [(n,p) for n,p in q.named_parameters() if id(p) in ids]
    assert len(named) == len(ids) == len(selected) and all(p.requires_grad for n,p in named)
    assert args.deactive_amp and state['dtype'] == torch.bfloat16
    from quantize.int_linear import QuantLinear
    mods = [(n,m) for n,m in q.named_modules() if isinstance(m,QuantLinear)]
    assert len(mods)==7 and all(m.weight_quantizer.n_bits==4 and m.act_quantizer.n_bits==8 for n,m in mods)
    assert all(not hasattr(m.act_quantizer.forward, '_group64') for n,m in mods)
    truncate_scale(q,args)  # Native pre-forward operation; no optimizer update.
    initial = [p.detach().cpu().clone() for n,p in named]
    def tensor_sha(t): return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    initial_sha = {n:tensor_sha(p) for n,p in named}
    groups = {k:[i for i,(n,p) in enumerate(named) if k in n] for k in ('text','vision','audio','all_in_one')}
    def vector(gs, indices=None):
        ix=range(len(gs)) if indices is None else indices
        return torch.cat([(torch.zeros_like(initial[i]) if gs[i] is None else gs[i]).float().flatten() for i in ix])
    def stats(gs):
        v=vector(gs)
        assert torch.isfinite(v).all()
        return {'norm':v.norm().item(),'zero_fraction':(v==0).float().mean().item(),
                'unused_parameters':[named[i][0] for i,g in enumerate(gs) if g is None],
                'group_norms':{k:vector(gs,ix).norm().item() for k,ix in groups.items() if ix}}
    def compare(a,b):
        a,b=vector(a),vector(b); na,nb=a.norm(),b.norm()
        return {'cosine':float(torch.dot(a,b)/(na*nb)) if na>0 and nb>0 else None,
                'relative_difference_to_first':float((b-a).norm()/na) if na>0 else None}
    def mix(gt,gv,ct,cv):
        return [None if a is None and b is None else
                ct*(torch.zeros_like(initial[i],dtype=torch.float32) if a is None else a.float())+
                cv*(torch.zeros_like(initial[i],dtype=torch.float32) if b is None else b.float())
                for i,(a,b) in enumerate(zip(gt,gv))]
    def adam(gs,dtype):
        ps=[torch.nn.Parameter(p.to(dtype).clone()) for p in initial]
        opt=torch.optim.AdamW(ps,lr=.05,weight_decay=0)
        for p,g in zip(ps,gs): p.grad=None if g is None else g.to(dtype).clone()
        before=[p.detach().float().clone() for p in ps];opt.step()
        return [None if g is None else p.detach().float()-b for p,b,g in zip(ps,before,gs)]
    result={**provenance,'layer':0,'samples':[],'parameter_initial_sha256':initial_sha,
            'parameters':[{'name':n,'shape':list(p.shape),'dtype':str(p.dtype)} for n,p in named],
            'scope':'Original global per-token W4A8 MAS initialization, only first eight cached examples. No model updates or CMC/checkpoint saving.',
            'numerics':'Two native BF16 modal-mean backward passes, then FP32 gradient recombination. This need not be bitwise identical to direct BF16 joint-loss backward; sample0 measures that discrepancy.',
            'optimizer':{'lr':.05,'weight_decay':0,'betas':[.9,.999],'eps':1e-8,'state':'new zero state per sample per objective; CPU parameter clones only'},
            'verified':False}
    for j in range(8):
        started=time.monotonic()
        x=state['quant_inps'][j]
        a,v,t=state['multi_modal_mask_cache'][j]
        assert a is None and t.dtype==v.dtype==torch.bool and not (t&v).any() and (t|v).all()
        with state['traincast']():
            out=q(x.unsqueeze(0) if x.dim()==2 else x,attention_mask=state['attention_mask_cache'][j],
                  position_embeddings=state['position_embeddings_cache'][j],multi_modal_mask=(a,v,t))[0]
            fp=state['fp_inps'][j]
            diff=(out-fp).abs();et=(diff*t).sum();ev=(diff*v).sum();dt=t.sum();dv=v.sum();d=dt+dv
            assert out.shape==fp.shape==t.shape==v.shape and dt>0 and dv>0
            mt,mv=et/dt,ev/dv
            direct=((diff*t).sum()+(.5*(diff*v)).sum())/d
        params=[p for n,p in named]
        def grad(z,retain):
            return [None if g is None else g.detach().cpu() for g in torch.autograd.grad(z,params,allow_unused=True,retain_graph=retain)]
        gt=grad(mt,True);gv=grad(mv,j==0)
        combined={'L0':mix(gt,gv,float(dt/d),float(.5*dv/d)),
                  'L1':mix(gt,gv,float(dt/d),float(dv/d)),'L2':mix(gt,gv,.5,.5)}
        row={'sample_index':j,'hidden_coordinate_counts':{'text':int(dt),'vision':int(dv)},
             'token_counts':{'text':int(dt)//out.shape[-1],'vision':int(dv)//out.shape[-1]},
             'native_losses':{'Et':float(et),'Ev':float(ev),'Mt':float(mt),'Mv':float(mv),'public_half_direct':float(direct)},
             'input_sha256':tensor_sha(x),'teacher_output_sha256':tensor_sha(fp),
             'text_mask_sha256':tensor_sha(t),'vision_mask_sha256':tensor_sha(v),
             'zero_residual_fraction':float((diff==0).float().mean()),
             'modal_gradient':{'text':stats(gt),'vision':stats(gv),'comparison':compare(gt,gv)},
             'combined_gradient':{k:stats(g) for k,g in combined.items()},
             'combined_comparisons':{a+'__'+b:compare(combined[a],combined[b]) for a,b in [('L0','L1'),('L1','L2'),('L0','L2')]}}
        if j==0:
            direct_grad=grad(direct,False)
            row['direct_public_half_vs_recombined_L0']={**compare(direct_grad,combined['L0']),'direct_stats':stats(direct_grad)}
        row['fresh_adam_update']={}
        for label,dtype in [('native_bf16_cpu',torch.bfloat16),('fp32_cpu',torch.float32)]:
            updates={k:adam(g,dtype) for k,g in combined.items()}
            row['fresh_adam_update'][label]={'norms':{k:stats(g)['norm'] for k,g in updates.items()},
                'comparisons':{a+'__'+b:compare(updates[a],updates[b]) for a,b in [('L0','L1'),('L1','L2'),('L0','L2')]}}
        assert all(torch.equal(p.detach().cpu(),original) for (n,p),original in zip(named,initial))
        row['seconds']=time.monotonic()-started;result['samples'].append(row)
        (stage/'gradient-diagnostic.partial.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'sample':j,'seconds':row['seconds'],'gradient':row['combined_comparisons'],'adam_bf16':row['fresh_adam_update']['native_bf16_cpu']['comparisons']}),flush=True)
        del out,diff,mt,mv,direct
    result.update(verified=True,model_optimizer_steps=0,model_parameters_unchanged=True,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (stage/'gradient-diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'masquant-repro')
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--gpu-cap-mib',type=int,default=8192)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--author-local',type=Path)
    a=p.parse_args();root=a.root.resolve();stage=a.stage.resolve()
    author=a.author_local.resolve() if a.author_local else root/'author/masquant'
    assert sha(author/'main.py')==MAIN_SHA and sha(author/'quantize/masquant.py')==MAS_SHA
    source=instrument((author/'quantize/masquant.py').read_text(encoding='utf8'))
    if a.check_only:
        print(json.dumps({'syntax_verified':True,'insertions':2,'original_mas_sha256':MAS_SHA}));return
    assert stage!=root and root not in stage.parents and stage not in root.parents
    stage.mkdir(parents=True,exist_ok=True)
    assert not (stage/'gradient-diagnostic.json').exists(),'Use a fresh diagnostic stage'
    cache=author/f'cache/dataloader_{MODEL}_text-vision_128.cache'
    assert sha(cache)==CACHE_SHA
    cwd=stage/'runtime';(cwd/'cache').mkdir(parents=True,exist_ok=True)
    link=cwd/'cache'/cache.name
    if not link.exists():link.symlink_to(cache)
    assert link.is_symlink() and link.resolve()==cache.resolve()
    (stage/'instrumented_masquant.py').write_text(source,encoding='utf8')
    sys.dont_write_bytecode=True;sys.path.insert(0,str(author));os.environ['inference_mode']='split_scales'
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(a.gpu_cap_mib*2**20/torch.cuda.get_device_properties(0).total_memory)
    import main as entry
    module=importlib.import_module('quantize.masquant')
    provenance={'cache_sha256':CACHE_SHA,'author_mas_sha256':MAS_SHA,'author_main_sha256':MAIN_SHA,
                'probe_sha256':sha(Path(__file__)),'instrumented_mas_sha256':sha(stage/'instrumented_masquant.py'),
                'torch':torch.__version__,'model':str(root/'models'/MODEL),'visible_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
                'raw_activation_stats_sha256':sha(root/'results/w4a8-work'/f'{MODEL}-text-vision-128.pt')}
    module._normalization_probe=lambda state:run_probe(state,stage,provenance)
    module._DiagnosticComplete=DiagnosticComplete
    exec(compile(source,str(stage/'instrumented_masquant.py'),'exec'),module.__dict__)
    entry.masquant=module.masquant
    import pdb
    def fail_debug(*args,**kwargs):raise RuntimeError('Author numeric diagnostic reached pdb')
    pdb.set_trace=fail_debug
    argv=['--model',str(root/'models'/MODEL),'--mode','train','--epochs','2','--wbits','4','--abits','8',
          '--let','--loss_multi_modal_mae_alpha','--dataset-type','text-vision','--nsamples','128','--seed','2',
          '--batch_size','1','--let_lr','0.05','--symmetric','--group_size','0','--act-scales',
          str(root/'results/w4a8-work'/f'{MODEL}-text-vision-128.pt'),'--output_dir',str(stage/'author-log')]
    os.chdir(cwd)
    try:entry.main_entry(argv)
    except DiagnosticComplete:pass
    else:raise RuntimeError('Diagnostic interception did not stop the original trainer')
    assert (stage/'gradient-diagnostic.json').exists()
    assert not list(stage.rglob('mas_parameters.pth'))
    print('Eight-sample gradient diagnostic completed without model optimizer steps',flush=True)


if __name__=='__main__':main()
