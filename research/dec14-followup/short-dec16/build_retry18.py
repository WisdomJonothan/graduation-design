from pathlib import Path
s=Path('ocr18.py').read_text().replace("variant=a.output.name.split('-')[0]","""variant=a.output.name.split('-')[0].replace('retry','ocr')
old=a.output.parent/(variant+'-draw1-seed3-author')
def readrows(p):return list(map(json.loads,p.read_text().splitlines()))
prev={r['doc_id']:r for r in readrows(old/'predictions.jsonl')}
traces={r['doc_id']:r for r in readrows(old/'input_tensor_trace.jsonl')}
missing={i for i,r in prev.items() if r['failure'] is not None}
assert len(missing)==22 and len(prev)==len(traces)==1000
assert all(prev[i]['failure']['error']=='OutOfMemoryError' for i in missing)
""").replace("        current[0]=int(requests[0].args[3])","""        doc=int(requests[0].args[3])
        if doc not in missing:return [prev[doc]['prediction']]
        torch.cuda.empty_cache()
        current[0]=doc""").replace('            stream.write','            assert row==traces[i]\n            stream.write').replace('assert seen==set(range(n))','assert seen==missing').replace('len(decisions)==n','len(decisions)==len(missing)').replace('counts==[n]*252','counts==[len(missing)]*252').replace("'12800'","'22000'").replace('assert set(tokens)==set(range(1000))',"""assert set(tokens)==missing
combined={r['doc_id']:r for r in readrows(a.output/'predictions.jsonl')}
assert len(combined)==1000 and all(not r['failure'] for r in combined.values())
assert all(combined[i]['prediction']==prev[i]['prediction'] for i in prev if i not in missing)
(a.output/'combined_trace.jsonl').write_text((old/'input_tensor_trace.jsonl').read_text())
(a.output/'combined_tokens.jsonl').write_text((old/'token_trace.jsonl').read_text()+(a.output/'token_trace.jsonl').read_text())
assert {r['doc_id'] for r in readrows(a.output/'combined_tokens.jsonl')}==set(range(1000))""")
compile(s,'retry18.py','exec')
Path('retry18.py').write_text(s)
q=Path('ocr18.sh').read_text().replace('entry=ocr18','entry=retry18').replace('^ocr(','^retry(').replace('-ge 14000','-ge 23000').replace('export HF_DATASETS_OFFLINE','export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_OFFLINE')
Path('retry18.sh').write_text(q)
