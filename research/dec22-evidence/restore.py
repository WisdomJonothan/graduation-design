"""Intervene at a single decoder block, leaving the input on the quantized trajectory."""
import json
from safetensors import safe_open
import torch
def replace_one(model,i,root):
 assert i in [0,6,13,20,27,35]
 llm=model.model.language_model
 assert len(llm.layers)==36
 if 'models.modeling_qwen2_5_vl' in type(model).__module__:
  from models.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer
 else:
  from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer
 layer=Qwen2_5_VLDecoderLayer(llm.config,i)
 weights=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
 prefix=f'model.layers.{i}.'
 sd={}
 for k in layer.state_dict():
  with safe_open(root/weights[prefix+k],framework='pt',device='cpu') as f:sd[k]=f.get_tensor(prefix+k)
 layer.load_state_dict(sd,strict=True)
 llm.layers[i]=layer.to(device='cuda',dtype=torch.bfloat16).eval()
 print('restored original block',i,type(layer),flush=True)
