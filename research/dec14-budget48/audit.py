from pathlib import Path
from itertools import combinations
import json
root=Path('.')
data={}
summary={}
plan=json.loads((root/'plan.json').read_text())['original_doc_ids']
for file in sorted(root.glob('rank-*/pilot-summary.json')):
 d=file.parent
 r=d.name[5:]
 s=json.loads(file.read_text())
 rows=[json.loads(l) for l in (d/'per_question_scores.jsonl').read_text().splitlines()]
 assert [v['original_doc_id'] for v in rows]==plan and len(plan)==48
 assert not (d/'failures.jsonl').read_text().strip()
 data[r]={v['question_id']:v['score'] for v in rows}
 assert len(data[r])==48 and abs(sum(data[r].values())/48*100-s['percent'])<1e-6
 summary[r]=[round(s['percent'],3),s['cmc_bytes'],round(s['gpu_peak_mib']),sum(x['generated_tokens']==128 for x in s['rows'])]
pairs={}
for a,b in combinations(sorted(data,key=float),2):
 assert data[a].keys()==data[b].keys()
 ds=[data[b][q]-data[a][q] for q in data[a]]
 pairs[a+' to '+b]=[sum(t>0 for t in ds),sum(t==0 for t in ds),sum(t<0 for t in ds),round(sum(ds)*100/48,3)]
print(json.dumps(dict(fields=['percent','cmc_bytes','peak_MiB','length_128'],scores=summary,paired_fields=['improved','same','worse','delta_points'],paired=pairs),indent=2))
