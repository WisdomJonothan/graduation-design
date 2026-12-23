from functools import lru_cache
import torch
from transformers import AutoTokenizer

@lru_cache(None)
def suffix(index):
    tokenizer=AutoTokenizer.from_pretrained('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct',local_files_only=True)
    prompts=[
        'What is the main subject in this image?',
        'What color is the most prominent object?',
        'Where is this scene taking place?',
        'What word is most clearly visible? If there is no readable text, answer none.'
    ]
    text=prompts[index]+' Answer with a single word or short phrase.<|im_end|>\n<|im_start|>assistant\n'
    return tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids

def short_inputs(example, i):
    ids=example['input_ids']
    end=(ids[0]==151653).nonzero().flatten()
    assert len(end)==1
    prompt=torch.cat((ids[:,:int(end[0])+1],suffix(i%4)),1)
    assert (prompt==151655).sum()==(ids==151655).sum()
    return dict(example,input_ids=prompt,attention_mask=example['attention_mask'].new_ones(prompt.shape))
