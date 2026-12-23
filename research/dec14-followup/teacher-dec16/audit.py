import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
root=Path(__file__).resolve().parent
tokenizer=AutoTokenizer.from_pretrained('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct', local_files_only=True)
paths=[root/f'draw{d}-{i:03d}.pt' for d in (1,2) for i in range(128)]
while not all(p.is_file() for p in paths):
    time.sleep(30)
report={}
for d in ('draw1','draw2'):
    rows=[]
    for i in range(128):
        row=torch.load(root/f'{d}-{i:03d}.pt',map_location='cpu',weights_only=True)
        assert row['index']==i and row['draw']==d
        probs=row['top_probs']
        assert probs.shape==row['top_ids'].shape==(len(row['answer']),64)
        assert torch.isfinite(probs).all() and (probs>=0).all()
        assert torch.allclose(probs.sum(-1)+row['remaining_mass'],torch.ones(len(probs)),atol=1e-5)
        rows.append(row)
    report[d]=dict(images=len(rows),tokens=sum(len(r['answer']) for r in rows),
                   ended=sum(int(r['answer'][-1]) in (151645,151643) for r in rows),
                   mean_top64_mass=float(torch.cat([r['top_probs'] for r in rows]).sum(-1).mean()),
                   examples=[tokenizer.decode(r['answer']) for r in rows[:3]])
(root/'verified.json').write_text(json.dumps(report,indent=2))
