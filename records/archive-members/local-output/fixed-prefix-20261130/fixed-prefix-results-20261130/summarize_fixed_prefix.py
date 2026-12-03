import json,re,statistics
from pathlib import Path
root=Path('results')
def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def read_run(label,cache):
    p=root/f'fixed-prefix-{label}-cache{cache}-20261130'
    rows=read_lines(p/'fixed_prefix.jsonl')
    assert len(rows)==16 and not (p/'failures.jsonl').read_text().strip()
    return {row['doc_id']:row for row in rows}
def words(text):
    return re.findall(r'\w+',text.casefold())
def contains_answer(pred,answer):
    p=words(pred);a=words(answer)
    return bool(a) and any(p[i:i+len(a)]==a for i in range(len(p)-len(a)+1))
def repeat_start(ids):
    for i in range(len(ids)):
        for n in range(1,9):
            if i+3*n<=len(ids) and ids[i:i+n]*3==ids[i:i+3*n]:
                return i+1
    return None
def first_diff(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))+1 if len(a)!=len(b) else None)
bf=root/'decode-control-bf16-cache1-20261119'
samples={x['doc_id']:x['doc'] for x in json.loads((bf/'samples.json').read_text())['textvqa_val']}
runs={(m,c):read_run(m,c) for m in ('bf16','a4','noact') for c in (1,0)}
rows=[];summary={}
for (label,cache),run in runs.items():
    old=root/f'decode-control-{label}-cache{cache}-20261119'
    preds=read_lines(old/'predictions.jsonl');traces=read_lines(old/'token_trace.jsonl')
    ref_traces={p['doc_id']:t for p,t in zip(read_lines(bf/'predictions.jsonl'),read_lines(bf/'token_trace.jsonl'))}
    for pred,trace in zip(preds,traces):
        i=pred['doc_id'];probe=run[i]
        assert len({r[i]['pixel_sha256'] for r in runs.values()})==1
        s=probe['steps'];answers=sorted(set(samples[i]['answers']))
        rows.append({'doc_id':i,'model':label,'cache':cache,'question':samples[i]['question'],'annotated_answers':answers,'prediction':pred['prediction'],'answer_substrings':[a for a in answers if contains_answer(pred['prediction'],a)],'free_first_diff_vs_bf16':first_diff(trace['output_ids'],ref_traces[i]['output_ids']),'free_repeat_start':repeat_start(trace['output_ids']),'free_length':len(trace['output_ids']),'free_final_eos':trace['output_ids'][-1]==ref_traces[i]['output_ids'][-1],'fixed_first_content_diff':next((v['pos']+1 for v in s[:-1] if v['top']!=v['ref']),None),'fixed_eos_rank':s[-1]['ref_rank'],'fixed_first_cache_diff':next((j+1 for j,(u,v) in enumerate(zip(s,runs[label,1-cache][i]['steps'])) if u['top']!=v['top']),None)})
    v=[x for x in rows if (x['model'],x['cache'])==(label,cache)]
    summary[f'{label}-cache{cache}']={'all_content_top1':sum(x['fixed_first_content_diff'] is None for x in v),'eos_top1':sum(x['fixed_eos_rank']==1 for x in v),'median_eos_rank':statistics.median(x['fixed_eos_rank'] for x in v),'cache_top1_diff_samples':sum(x['fixed_first_cache_diff'] is not None for x in v),'free_answer_substring_present':sum(bool(x['answer_substrings']) for x in v),'free_repeat_samples':sum(x['free_repeat_start'] is not None for x in v)}
(root/'fixed-prefix-summary-20261130.json').write_text(json.dumps({'summary':summary,'rows':rows,'note':'Answer substring and three consecutive identical token spans of length 1-8 are diagnostics, not scores. Positions are 1-based.'},ensure_ascii=False,indent=2))
print(json.dumps(summary,indent=2))
