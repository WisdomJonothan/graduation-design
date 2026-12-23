from pathlib import Path
from textwrap import indent
s=Path('rank6.py').read_text()
s=s.replace('import textvqa_by_manifest as formal','import ocr_full_candidate as formal')
s=s.replace('def traced(model_path,model,out,limit):\n    assert limit==n in (286,1000)','''variant=a.output.name.split('-')[0]
assert variant in ('ocrbase','ocrscale','ocrrank','ocrboth')
dynamic=variant in ('ocrscale','ocrboth')
rerank=variant in ('ocrrank','ocrboth')
def traced(model_path,model,out):
    assert n==1000''')
i=s.index('    mapping=torch');j=s.index('    from rank_features');k=s.index('    until=formal')
s=s[:i]+'    if dynamic:\n'+indent(s[i:j],'    ')+'    if rerank:\n'+indent(s[j:k],'    ')+s[k:]
s=s.replace("'original_doc_id':ids[i],'question_id':manifest['question_ids'][i],","")
s=s.replace('            pending[0]=True','            if not rerank:return generate(**kwargs)\n            pending[0]=True').replace('original(model_path,model,out,limit)','original(model_path,model,out)')
i=s.index('    assert len(decisions)');j=s.index('    assert counts==');k=s.index('    return result\nargv=')
s=s[:i]+'    if rerank:\n'+indent(s[i:j],'    ')+'    if dynamic:\n'+indent(s[j:k],'    ')+s[k:]
s=s[:s.index('rows=[json.loads')].replace("'--dataset','textvqa'","'--dataset','ocrbench'").replace("'--plan',str(plan),","")
s+="""
r=json.loads((a.output/'summary.json').read_text())['results']['ocrbench']
assert not (a.output/'failures.jsonl').read_text().strip()
tokens={x['doc_id']:x['output_ids'] for x in map(json.loads,(a.output/'token_trace.jsonl').read_text().splitlines())}
assert set(tokens)==set(range(1000))
result=dict(variant=variant,n=1000,official=r)
if rerank:
    dec=json.loads((a.output/'decisions.json').read_text())
    assert all(tokens[x['doc_id']][0]==(x['ids'][1] if x['swap'] else x['post_penalty_top']) for x in dec)
    result['swaps']=sum(r['swap'] for r in dec)
(a.output/'diagnostic-summary.json').write_text(json.dumps(result,indent=2))
print(result)
"""
compile(s,'ocr18.py','exec')
Path('ocr18.py').write_text(s)
q=Path('only18.sh').read_text().replace('entry=only18','entry=ocr18').replace('test "$mode" = only18','[[ "$mode" =~ ^ocr(base|scale|rank|both)$ ]]')
q=q.replace('entry=ocr18','''while pgrep -u "$USER" -f '^bash only18[.]sh ' >/dev/null;do sleep 45;done
entry=ocr18''')
Path('ocr18.sh').write_text(q)
