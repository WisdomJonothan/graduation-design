"""Original-initialization MAS, one fixed normalization/grouping factorial arm."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve();STAGE=HERE.parent
sys.path.append('/homeB/wujiaheng/masquant-train-group64-20261203')
import launch_train_modal64 as modal
base=modal.base
PROFILE=json.loads((STAGE/'arm.json').read_text())
base.require(PROFILE in ({'activation_bits':4,'order':'contiguous'},{'activation_bits':4,'order':'modal'},{'activation_bits':8,'order':'global'}),'Unregistered factorial profile')
native_args=base.author_args


def author_args(project,output):
    argv=native_args(project,output);argv[argv.index('--abits')+1]=str(PROFILE['activation_bits']);return argv


def prepare(stage,project):
    from prepare_normalized_overlay import build_overlay
    base.require(stage==STAGE,'Use the stage-specific immutable profile')
    base.require(base.digest(Path(base.__file__))==modal.BASE_SHA,'Historical recorder changed')
    author=project/'author/masquant';model=project/'models'/base.MODEL;cache=author/'cache'/base.CACHE
    stats=project/'results/w4a8-work'/f'{base.MODEL}-text-vision-128.pt'
    base.require(base.digest(cache)==base.CACHE_SHA,'Frozen original calibration cache changed')
    base.require(base.digest(author/'main.py')==base.AUTHOR_MAIN and base.digest(author/'quantize/masquant.py')==base.AUTHOR_MAS,'Base author source changed')
    source=build_overlay(author,stage/'source',PROFILE['order'])
    cwd=stage/'runtime';(cwd/'cache').mkdir(parents=True,exist_ok=True);link=cwd/'cache'/base.CACHE
    if not link.exists():link.symlink_to(cache)
    base.require(link.is_symlink() and link.resolve()==cache.resolve(),'Wrong calibration cache link')
    index=model/'model.safetensors.index.json';shards=sorted(set(base.read(index)['weight_map'].values()))
    inputs=[model/'config.json',index,stats,HERE,HERE.with_name('arm.json'),HERE.with_name('prepare_normalized_overlay.py'),HERE.with_name('launch_train_modal64.py'),HERE.with_name('mas_modal64_activation.py'),Path(base.__file__),modal.MAPPING]
    inputs += [model/s for s in shards]
    hashes={str(p):base.digest(p) for p in inputs};hashes[str(cache)]=base.CACHE_SHA
    base.require(hashes[str(modal.MAPPING)]==modal.MAPPING_SHA,'Frozen ordering changed')
    frozen={'scope':'Loss normalization diagnostic, original initialization; not claimed author default.',
            'inputs_sha256':hashes,'source':source,'project':str(project),'cwd':str(cwd),
            'author_arguments':author_args(project,Path('{fresh_attempt}')/'training'),'resume':None,
            'weight_bits':4,'author_group_size_for_weights':0,'dynamic_activation_bits':PROFILE['activation_bits'],
            'activation_group_width':None if PROFILE['order']=='global' else 64,'order':PROFILE['order'],
            'mapping':str(modal.MAPPING) if PROFILE['order']=='modal' else None,'mapping_sha256':modal.MAPPING_SHA if PROFILE['order']=='modal' else None,
            'loss':'0.5*(Et/dt+Ev/dv), native BF16 reductions','vision_loss_coefficient':'per-modality mean, equal',
            'optimizer_updates_per_layer_scheduled':256,'layers':36,'smoke_updates':base.SMOKE_STEPS,
            'torch_allocator_cap_mib':base.CAP_MIB,'inference_mode':'split_scales'}
    p=stage/'training-registered.json'
    if p.exists():base.require(base.read(p)==json.loads(json.dumps(frozen)),'Changed profile/code: use a fresh stage')
    else:base.write(p,frozen)
    return p


native_record=base.record_training


def record(torch,int_linear,scaler_class,smoke):
    result=native_record(torch,int_linear,scaler_class,smoke)
    if PROFILE['activation_bits']==8:
        counts,groups=result[:2];original=int_linear.quantize_activation
        def observe(q,kind,z,*,group_width=64):
            value=original(q,kind,z,group_width=group_width)
            if q.n_bits==8 and q.enable:
                counts[kind]+=1;groups[kind]+=z.numel()//z.shape[-1]
            return value
        int_linear.quantize_activation=observe
    if smoke:
        observed=[];scaler=scaler_class.__call__
        def checked(self,loss,optimizer,*args,**kwargs):
            state=sys._getframe(1).f_locals
            audio,image,text=state['multi_modal_mask_cache'][state['j']]
            base.require(audio is None and image is not None and text is not None,'Expected the original VL masks')
            error=(state['quant_out'].detach().float()-state['fp_inps'][state['j']].detach().float()).abs()
            # Independent FP32 masked selection; allow BF16 loss reduction rounding.
            reference=(error.masked_select(text).mean()+error.masked_select(image).mean())*.5
            torch.testing.assert_close(loss.detach().float(),reference,rtol=.02,atol=1e-5)
            observed.append({'sample':state['j'],'native_loss':float(loss.detach()),'independent_fp32_modal_mean':float(reference),
                             'relative_error':float((loss.detach().float()-reference).abs()/reference.clamp_min(1e-12))})
            base.write(STAGE/'normalization-smoke.json',{'objective':'equal average of separate text/vision means','checks':observed})
            return scaler(self,loss,optimizer,*args,**kwargs)
        scaler_class.__call__=checked
    return result


modal.HERE=HERE
base.HERE=HERE
base.STAGE=STAGE
base.author_args=author_args
base.prepare=prepare
base.record_training=record
base.train=modal.train if PROFILE['order']=='modal' else modal.original_train

if __name__=='__main__':base.main()
