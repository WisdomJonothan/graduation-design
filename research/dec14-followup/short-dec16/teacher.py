from short_inputs import short_inputs
"""Record BF16 teacher output distributions using the two original calibration caches."""
from pathlib import Path
import json
import sys
import torch
from transformers import Qwen2_5_VLForConditionalGeneration

root=Path(__file__).resolve().parent
shard=int(sys.argv[1])
assert shard in range(3)
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(12000*2**20/torch.cuda.get_device_properties(0).total_memory)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
    '/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct',
    torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',
    device_map={'':0},local_files_only=True).to('cuda').eval()
sources=json.loads((root.parent/'experiment-2-inputs.json').read_text())['sources']
for draw in ('draw1','draw2'):
    data=torch.load(sources[draw]['path'],map_location='cpu',weights_only=False)
    assert len(data)==128
    for i in range(shard,128,3):
        path=root/f'{draw}-{i:03d}.pt'
        if path.exists():
            continue
        batch={k:v.cuda() for k,v in short_inputs(data[i],i).items()}
        with torch.inference_mode():
            generated=model.generate(**batch,do_sample=False, num_beams=1, max_new_tokens=32,
                                     use_cache=True, output_logits=True, return_dict_in_generate=True,
                                     repetition_penalty=1.0,temperature=None,top_p=None,top_k=None)
            ids=generated.sequences[0,batch['input_ids'].shape[1]:]
            logits=torch.cat(generated.logits,dim=0).float()
            assert 0<len(ids)==len(logits)<=32 and torch.isfinite(logits).all()
            probs,indices=torch.topk(logits.softmax(-1),64,dim=-1)
            assert torch.equal(ids,logits.argmax(-1))
            record=dict(prompt=batch["input_ids"].cpu(),draw=draw,index=i,answer=ids.cpu(),top_ids=indices.cpu().int(),
                        top_probs=probs.cpu(),remaining_mass=(1-probs.sum(-1)).clamp_min(0).cpu())
            tmp=path.with_suffix('.partial')
            torch.save(record,tmp)
            tmp.replace(path)
            print(draw,i,len(ids),float(probs[:,0].mean()),flush=True)
            del generated,logits,batch
    del data
print('complete',flush=True)

