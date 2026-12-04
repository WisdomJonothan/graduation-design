"""Author-initialized A4 MAS calibration with a frozen matching modality order."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve()
HISTORICAL=Path('/homeB/wujiaheng/masquant-train-group64-20261203')
sys.path.append(str(HISTORICAL))
import launch_train_contiguous64 as base

STAGE=Path('/homeB/wujiaheng/masquant-train-modal64-20261204')
MAPPING=Path('/homeB/wujiaheng/masquant-group64-20261201/mapping.pt')
MAPPING_SHA='bfb7e957e77d7289ac10be18878dd0dac8a50ba5e6ddf66e27c6d9ac75148621'
BASE_SHA='0d5badba7600d236757f8271a30304e64c67f041c442303db456886a50234fdf'


def prepare(stage,project):
    from prepare_modal64_overlay import build_overlay
    base.require(base.digest(Path(base.__file__))==BASE_SHA,'Baseline launcher changed')
    author=project/'author/masquant';model=project/'models'/base.MODEL
    cache=author/'cache'/base.CACHE
    stats=project/'results/w4a8-work'/f'{base.MODEL}-text-vision-128.pt'
    base.require(base.digest(cache)==base.CACHE_SHA and base.digest(MAPPING)==MAPPING_SHA,'Frozen calibration cache/order changed')
    base.require(base.digest(author/'main.py')==base.AUTHOR_MAIN and base.digest(author/'quantize/masquant.py')==base.AUTHOR_MAS,'Original trainer/loss changed')
    overlay=build_overlay(author,stage/'source')
    cwd=stage/'runtime';(cwd/'cache').mkdir(parents=True,exist_ok=True)
    link=cwd/'cache'/base.CACHE
    if not link.exists():link.symlink_to(cache)
    base.require(link.is_symlink() and link.resolve()==cache.resolve(),'Wrong fixed cache link')
    index=model/'model.safetensors.index.json';shards=sorted(set(base.read(index)['weight_map'].values()))
    source=[model/'config.json',index,stats,HERE,HERE.with_name('prepare_modal64_overlay.py'),HERE.with_name('mas_modal64_activation.py'),Path(base.__file__),MAPPING]
    source += [model/n for n in shards]
    sources={str(p):base.digest(p) for p in source};sources[str(cache)]=base.CACHE_SHA
    frozen={'scope':'A4 calibration from original initialization; frozen old A8-derived modality orders, no QA labels.',
            'inputs_sha256':sources,'source':overlay,'project':str(project),'cwd':str(cwd),
            'author_arguments':base.author_args(project,Path('{fresh_attempt}')/'training'),'resume':None,
            'weight_bits':4,'author_group_size_for_weights':0,'dynamic_activation_bits':4,
            'activation_group_width':64,'order':'frozen modal, identical in calibration and inference',
            'mapping':str(MAPPING),'mapping_sha256':MAPPING_SHA,'vision_loss_coefficient':.5,
            'optimizer_updates_per_layer_scheduled':256,'layers':36,'smoke_updates':base.SMOKE_STEPS,
            'torch_allocator_cap_mib':base.CAP_MIB,'inference_mode':'split_scales'}
    marker=stage/'training-registered.json'
    if marker.exists():base.require(base.read(marker)==json.loads(json.dumps(frozen)),'Use a new stage for changed source/inputs')
    else:base.write(marker,frozen)
    return marker


original_train=base.train


def train(stage,project,phase,attempt):
    import torch
    base.require(base.digest(MAPPING)==MAPPING_SHA,'Frozen ordering changed')
    sys.path.insert(0,str(stage/'source'))
    import models.int_qwen_vl_layer as layer_module
    from quantize.int_linear import QuantLinear
    from quantize.mas_contiguous64_activation import bind_orders
    mapping=torch.load(MAPPING,map_location='cpu',weights_only=True)['mappings']
    original=layer_module.QuantQwenDecoderLayerV2
    bound=[]
    def constructor(*args,**kwargs):
        index=kwargs['layer_idx'];layer=original(*args,**kwargs);count=0
        for name,module in layer.named_modules():
            if not isinstance(module,QuantLinear):continue
            key=f'model.language_model.layers.{index}.{name}';entry=mapping[key];device=module.weight.device
            if name.endswith('down_proj'):
                base.require(torch.equal(entry['text'],entry['image']),'Expected text fallback for unmasked down projection')
            bind_orders(module.act_quantizer,entry['text'].to(device),entry['image'].to(device));count+=1
        base.require(count==7,'Wrong decoder projection coverage');bound.append(index)
        return layer
    layer_module.QuantQwenDecoderLayerV2=constructor
    try:original_train(stage,project,phase,attempt)
    finally:layer_module.QuantQwenDecoderLayerV2=original
    base.require(bound==([0] if phase=='smoke' else list(range(36))),'Missing/duplicated layer-order binding')
    base.write(attempt/'modal-binding.json',{'layers':bound,'projections':7*len(bound),'mapping_sha256':MAPPING_SHA,
               'nonpersistent_buffers':True,'order_helper_sha256':base.digest(HERE.with_name('mas_modal64_activation.py'))})


base.HERE=HERE
base.STAGE=STAGE
base.prepare=prepare
base.train=train

if __name__=='__main__':base.main()
