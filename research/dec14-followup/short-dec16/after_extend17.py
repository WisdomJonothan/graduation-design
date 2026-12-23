import json,subprocess,time,fcntl,sys
from pathlib import Path
root=Path(__file__).resolve().parent
groups=['draw1-seed3','draw2-seed4','draw1-seed4']
def read(p):return json.loads(p.read_text())
def ready():
    p=root/'scores_extend4.json'
    if not p.exists():return False
    r=read(p)
    return r['questions']['all']==1000 and all('updated' in r['groups'][g] and (root/f'extend4-{g}-author/diagnostic-summary.json').exists() for g in groups)
def run(wave):
    jobs=[]
    for g in wave:
        for mode in ('aligned','shift'):
            name=f'{mode}-{g}-author'
            path=root/name/'diagnostic-summary.json'
            if path.exists():continue
            with (root/(name+'.log')).open('a') as f:
                jobs.append((subprocess.Popen(['bash','gap17.sh',mode,g,'author'],cwd=root,stdout=f,stderr=subprocess.STDOUT),path))
    for job,path in jobs:
        if job.wait()!=0 or not path.exists():raise RuntimeError(str(path))
def report(wave):
    out={}
    for g in wave:
        scores={}
        for mode in ('verify4','aligned','shift'):
            folder=root/f'{mode}-{g}-author'
            rows=list(map(json.loads,(folder/'per_question_scores.jsonl').read_text().splitlines()))
            assert len(rows)==128 and read(folder/'coverage.json')['counts']==[128]*252
            ids=[x['question_id'] for x in rows]
            if mode=='verify4':ref=ids
            assert ids==ref
            scores[mode]=100*sum(x['score'] for x in rows)/128
        out[g]=scores
    (root/'gap17-results.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
if __name__=='__main__':
    lock=open(root/'after_extend17.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Waiting for three verified 1000-question results',flush=True)
    while not ready():
        if all((root/f'extend4-{g}-author/diagnostic-summary.json').exists() for g in groups):
            subprocess.run([sys.executable,'score_extend4.py'],cwd=root,check=True)
        else:time.sleep(90)
    print('Verified, starting new trials',flush=True)
    run(groups[:1]);report(groups[:1])
    run(groups[1:]);report(groups)
