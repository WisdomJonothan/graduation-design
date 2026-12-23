from pathlib import Path as P
import json,textwrap
s=P('rank6.py').read_text();ref=P('doc18.py').read_text()
s=s.replace('    counts=[0]*252','    counts=[0]*252\n    metric21=torch.zeros((n,252,4),device="cuda",dtype=torch.float32)\n    gate21=True')
a=ref.index('                    if gate21:');b=ref.index('                    picked=',a)
s=s.replace('                picked=',textwrap.indent(textwrap.dedent(ref[a:b]),' '*16)+'                picked=')
a=ref.index('        import numpy as np');b=ref.index("        (out/'coverage.json')",a)
s=s.replace("    (out/'coverage.json')",textwrap.indent(textwrap.dedent(ref[a:b]),' '*4)+"    (out/'coverage.json')")
s=s.replace("W4A4 dynamic with calibrated top2 rerank","W4A4 gate10 with calibrated top2 rerank").replace("baseline_first_mismatches=","changed_first_vs_ungated_baseline=").replace("(a.output/'diagnostic-summary.json').write_text","assert result['actual_first_mismatches']==0\n(a.output/'diagnostic-summary.json').write_text")
assert 'best<0.9' in s and "error21.npy" in s
compile(s,'textgate22.py','exec')
P('textgate22.py').open('x').write(s)
groups=['draw2-seed4','draw1-seed3','draw1-seed4','draw2-seed3','draw1-seed2','draw2-seed2']
jobs=[]
for g in groups:
 p=P('only18-inputs')/(g+'-author')
 assert len(json.loads((p/'plan.json').read_text())['question_ids'])==1000
 arm=json.loads((p/'registered.json').read_text())['arms']['author']
 assert all(P(arm[k]).exists() for k in ['mapping','cmc','scales'])
 assert (p/'out/input_tensor_trace.jsonl').is_file()
 for m in ['textgate']+(['docgate'] if g in groups[:4] else [])+(['ocrgate'] if g in groups[:2] else []):
  assert not P(m+'-'+g+'-author').exists()
  jobs.append([m,g])
assert len(jobs)==12
P('jobs22.json').open('x').write(json.dumps(jobs,indent=2))
