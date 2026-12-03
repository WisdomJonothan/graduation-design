import json,re
from pathlib import Path
r=Path('results')
def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
ref=r/'decode-control-bf16-cache1-20261119'
samples={x['doc_id']:x['doc'] for x in json.loads((ref/'samples.json').read_text())['textvqa_val']}
def words(s):
    return ' '.join(re.findall(r'\w+',s.casefold()))
rows=[]
for m in ('bf16','a4','noact'):
    for c in (1,0):
        p=r/f'decode-control-{m}-cache{c}-20261119'
        pred,traces=read(p/'predictions.jsonl'),read(p/'token_trace.jsonl')
        assert len(pred)==len(traces)==16 and all(x['failure'] is None for x in pred)
        for x,t in zip(pred,traces):
            q=samples[x['doc_id']]
            text=' '+words(x['prediction'])+' '
            found=sorted({a for a in q['answers'] if words(a) and ' '+words(a)+' ' in text})
            rows.append(dict(model=m,cache=c,doc_id=x['doc_id'],prediction=x['prediction'],answers_found=found,at_limit=len(t['output_ids'])==32,final_eos=len(t['output_ids'])-1 in t['eos_positions']))
        group=rows[-16:]
        print(m,c,'contains annotated text',sum(bool(x['answers_found']) for x in group),'end EOS',sum(x['final_eos'] for x in group))
(r/'free-decode-text-audit-20261130.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
