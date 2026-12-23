from pathlib import Path
from statistics import mean
import subprocess,fcntl,time,json
from after_extend17 import groups,root
def read(p):return json.loads(p.read_text())
def evaluate(g,mode,full):
    parts=[(mode,128)]
    if full:parts.append(({'verify4':'extend4','aligned':'aligned872','shift':'shift872'}[mode],872))
    scores={}
    for label,n in parts:
        d=root/f'{label}-{g}-author'
        assert read(d/'diagnostic-summary.json')['n']==n
        assert read(d/'coverage.json')['counts']==[n]*252 and not (d/'failures.jsonl').read_text().strip()
        rows=list(map(json.loads,(d/'per_question_scores.jsonl').read_text().splitlines()))
        assert len(rows)==n
        s={r['question_id']:r['score'] for r in rows}
        assert len(s)==n and not scores.keys()&s.keys()
        scores.update(s)
    return scores
def compare(full):
    out={}
    for g in groups:
        items={m:evaluate(g,m,full) for m in ['verify4','aligned','shift']}
        assert all(r.keys()==items['verify4'].keys() for r in items.values())
        out[g]={m:100*mean(s.values()) for m,s in items.items()}
        if full:
            from score_extend4 import fresh,q
            assert set(q)==items['verify4'].keys()
            out[g]['unseen_images']={m:100*mean(s[q[i]] for i in fresh) for m,s in items.items()}
    wins=sum(v['aligned']>max(v['verify4'],v['shift']) for v in out.values())
    avg={m:mean(v[m] for v in out.values()) for m in ['verify4','aligned','shift']}
    passed=wins>=2 and avg['aligned']>max(avg['verify4'],avg['shift'])
    summary=dict(n=1000 if full else 128,scores=out,average=avg,wins=wins,passed=passed)
    (root/('gap-full.json' if full else 'gap-screen.json')).write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
    return passed
if __name__=='__main__':
    lock=open(root/'expand_gap.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i in range(720):
        if all((root/f'{m}-{g}-author/diagnostic-summary.json').exists() for g in groups for m in ['aligned','shift']):break
        time.sleep(60)
    else:raise TimeoutError()
    if not compare(False):raise SystemExit(0)
    jobs=[]
    for mode in ['aligned872','shift872']:
        for g in groups:
            name=f'{mode}-{g}-author'
            with (root/(name+'.log')).open('a') as f:
                jobs.append(subprocess.Popen(['bash','gap872.sh',mode,g,'author'],cwd=root,stdout=f,stderr=subprocess.STDOUT))
    codes=[j.wait() for j in jobs]
    assert not any(codes),codes
    compare(True)
