from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
comparisons={
'clip6-pilot':'experiment-2-screening/draw1-seed3-mean',
'clip6-transfer-draw2':'experiment-2-screening/draw2-seed4-mean',
'clip6-refit-draw2':'experiment-2-screening/draw2-seed4-mean',
'clip6-fresh-draw1':'experiment-2-draw1-seed3-full/mean',
'clip6-fresh-draw2':'experiment-2-draw2-seed4-full/mean',
}
def scores(path):
    return {r['question_id']:r['score'] for r in map(json.loads,path.read_text().splitlines())}
report={}
for tag,base in comparisons.items():
    candidate=root/tag/'out-v1'
    if not (candidate/'paired.json').exists():
        continue
    a=scores(root/base/'out/per_question_scores.jsonl')
    b=scores(candidate/'per_question_scores.jsonl')
    assert len(b)==128 and b.keys()<=a.keys()
    d=np.array([b[q]-a[q] for q in b])
    row=dict(before=100*np.mean([a[q] for q in b]),after=100*np.mean(list(b.values())),
             delta=100*d.mean(), improved=int((d>0).sum()),worse=int((d<0).sum()))
    report[tag]=row
(root/'dec15-clip-pilot-summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

