from pathlib import Path
import json
def rows(f):return list(map(json.loads,f.read_text().splitlines()))
out={};ref=None;exclude=None
for m in ['base','scale','rank','both']:
 d=Path('ocr'+m+'-draw1-seed3-author')
 trace=rows(d/'input_tensor_trace.jsonl')
 missing={r['doc_id'] for r in rows(d/'failures.jsonl')}
 assert len(missing)==22 and len(trace)==1000
 if ref is None:ref=trace;exclude=missing
 assert trace==ref and missing==exclude
 s=json.loads((d/'samples.json').read_text())['ocrbench']
 vals={x['doc_id']:x['ocrbench_accuracy']['score'] for x in s if x['doc_id'] not in missing}
 assert len(vals)==978
 if m=='base':base=vals
 out[m]=dict(n=978,correct=sum(vals.values()),percent=100*sum(vals.values())/978,better=sum(vals[k]>base[k] for k in vals),worse=sum(vals[k]<base[k] for k in vals))
print(out)
Path('partial18.json').write_text(json.dumps(out,indent=2))
