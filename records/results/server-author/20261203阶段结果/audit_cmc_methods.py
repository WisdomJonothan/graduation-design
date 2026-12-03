import json,time
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path('../masquant-full-groups-20261201').resolve()))
from aggregate import prepare,paired,load_scores
from audit_budget_pilot import read_jsonl
from fit_widths import write_json
work=Path.cwd()
finish=work/'shuffle-full-stage/shuffle-full-paired.json'
while not finish.exists():
    time.sleep(30)
groups,questions=prepare()
methods={'uniform05':'rank05-full','fitted':'adaptive-full','shuffled':'shuffle-full'}
report={'scope':'Full matched W4A4 group64 comparisons at the same BF16 CMC storage and same author A8 calibration',
        'cmc_bytes_each':262545408,'tasks':{}}
for task,image_ids in groups.items():
    parts=['ocrbench'] if task=='ocrbench' else [f'text-part{i}' for i in range(4)]
    vectors={}
    documents=None
    for method,prefix in methods.items():
        values=[]
        docs=[]
        for part in parts:
            p=work/f'{prefix}-{part}'
            done=json.loads((p/'done.json').read_text())
            assert done['cmc_bf16_bytes']==262545408
            assert done['scales_per_token']==13104 and done['rank_ratio']==.05
            assert not (p/'failures.jsonl').read_text().strip()
            rows=sorted(json.loads((p/'samples.json').read_text())['ocrbench' if task=='ocrbench' else 'textvqa_val'],key=lambda r:r['doc_id'])
            docs.extend(r['doc'] for r in rows)
            values.extend(load_scores({'task':task},p,questions))
        if documents is None:documents=docs
        assert documents==docs
        vectors[method]=np.array(values)
    assert all(len(v)==len(image_ids) for v in vectors.values())
    contrasts={a+' minus '+b:paired(vectors[a]-vectors[b],image_ids) for a,b in [('fitted','uniform05'),('fitted','shuffled'),('shuffled','uniform05')]}
    report['tasks'][task]={'n':len(image_ids),'images':len(set(image_ids)),'scores':{m:100*float(v.mean()) for m,v in vectors.items()},'paired':contrasts}
write_json(work/'cmc-three-methods-full-paired.json',report)
print(json.dumps(report),flush=True)
