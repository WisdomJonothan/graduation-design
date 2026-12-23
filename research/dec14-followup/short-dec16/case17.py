from pathlib import Path
import json
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
def rows(d,f):return list(map(json.loads,(d/f).read_text().splitlines()))
out={}
for w in sorted(Path('.').glob('rerank17-*-author')):
 b=Path(w.name.replace('rerank17','verify4'))
 if 'draw2' in w.name and Path(w.name.replace('rerank17','fixrank17'),'diagnostic-summary.json').exists():w=Path(w.name.replace('rerank17','fixrank17'))
 ds=json.loads((w/'decisions.json').read_text())
 scores=[rows(d,'per_question_scores.jsonl') for d in (b,w)]
 toks=rows(w,'token_trace.jsonl')
 for r in ds:
  if not r['swap']:continue
  i=r['doc_id'];a,c=[tok.decode([k]) for k in r['ids']]
  if toks[i]['output_ids'][0]!=r['ids'][1]:continue
  key='format' if a.strip().casefold()==c.strip().casefold() else 'other'
  out.setdefault(key,[]).append(dict(group=w.name,i=i,first=a,second=c,delta=scores[1][i]['score']-scores[0][i]['score']))
for k,v in out.items():print(k,len(v),sum(t['delta'] for t in v),[(t['first'],t['second'],t['delta']) for t in v if t['delta']!=0])
Path('case17.json').write_text(json.dumps(out,indent=2))
