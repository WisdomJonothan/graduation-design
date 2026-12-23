from pathlib import Path as P
import sys
from types import SimpleNamespace as NS
import torch
from restore import replace_one
torch.set_num_threads(2)
root=P('/homeC/wujiaheng/masquant-repro')
path=root/'models/Qwen2.5-VL-3B-Instruct'
if sys.argv[1]=='mas':
 sys.path.insert(0,str(root/'author/masquant'))
 from models.modeling_qwen2_5_vl import Qwen2_5_VLConfig
 cfg=Qwen2_5_VLConfig.from_pretrained(path,local_files_only=True).text_config
 cfg._attn_implementation='flash_attention_2'
else:
 from transformers import Qwen2_5_VLConfig
 cfg=Qwen2_5_VLConfig.from_pretrained(path,local_files_only=True).text_config
 cfg._attn_implementation='sdpa'
model=NS(model=NS(language_model=NS(config=cfg,layers=[None]*36)))
model.__class__ if False else None
class Shell:
 __module__='models.modeling_qwen2_5_vl' if sys.argv[1]=='mas' else 'transformers'
m=Shell()
m.model=model.model
from unittest.mock import patch
with patch.object(torch.nn.Module,'to',lambda obj,*a,**kw:obj):
 for i in [0,6,13,20,27,35]:
  replace_one(m,i,path)
  m.model.language_model.layers[i]=None
print('strict weight checks passed',sys.argv[1])
