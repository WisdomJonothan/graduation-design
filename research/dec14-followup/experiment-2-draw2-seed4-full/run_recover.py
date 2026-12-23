import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

root=Path(__file__).resolve().parent
protocol=root.parent
screen=protocol/'experiment-2-screening'
locks=Path('/homeB/wujiaheng/masquant-full-groups-20261201')
arms=('mean','bt25','author')

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    return list(map(json.loads,p.read_text().splitlines()))

def save(p,data):
    temporary=p.with_suffix('.partial')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(p)

status=root/'status.json'
eval_root={arm:root/arm for arm in arms}
full_plan=read(root/'full-plan.json')
q=full_plan['question_ids']

def merge(arm,pilot,follow):
    sources=(pilot,follow)
    for path,count in zip(sources,(128,872)):
        marker=read(path/'done.json')
        assert marker['verified'] and marker['questions']==count and not marker['failures']
        assert not (path/'failures.jsonl').read_text().strip()
    scores={}
    trace={}
    for path in sources:
        for record in rows(path/'per_question_scores.jsonl'):
            qid=record['question_id']
            assert qid not in scores
            scores[qid]=record
        for record in rows(path/'input_tensor_trace.jsonl'):
            qid=record['question_id']
            assert qid not in trace
            trace[qid]=record
    assert len(scores)==len(trace)==1000 and all(scores[i]['original_doc_id']==v and trace[i]['original_doc_id']==v
        for i,v in zip(q,full_plan['original_doc_ids']))
    return scores,trace

while True:
    ready='Pilot complete' in (protocol/'budget-grid/pilot48/controller.log').read_text()
    if ready: break
    save(status,dict(state='waiting-for-prior-work',gpu=0,pair='draw2-seed4'))
    time.sleep(60)

for arm in arms:
    work=eval_root[arm]
    pilot=screen/f'draw2-seed4-{arm}'
    work.mkdir(exist_ok=True)
    for origin,target in ((pilot/'registered.json',work/'registered.json'),(root/'plan-872.json',work/'plan.json')):
        if target.exists():
            assert target.read_bytes()==origin.read_bytes()
        else:
            shutil.copyfile(origin,target)
    out=work/'out'
    log_path = work / 'run.log'

    def archive_loader_oom():
        if not out.exists() and not log_path.exists():
            return False
        assert not (out / 'predictions.jsonl').exists(), 'Preserve partial evaluation for review'
        assert log_path.exists() and 'OutOfMemoryError' in log_path.read_text(errors='replace')
        archive = work.parent / 'failed-attempts' / f'{arm}-{time.time_ns()}'
        archive.mkdir(parents=True)
        for artifact in (out, log_path):
            if artifact.exists():
                artifact.rename(archive / artifact.name)
        return True

    if not (out / 'done.json').exists():
        archive_loader_oom()
        cooldown = {}
        while not (out / 'done.json').exists():
            save(status, dict(state='waiting-for-gpu', arm=arm, questions_remaining=872, allowed_gpus=[0, 1, 3]))
            for gpu in (0, 3, 1):
                if time.monotonic() < cooldown.get(gpu, 0):
                    continue
                with (locks / f'gpu-{gpu}.lock').open('a') as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True))
                    if free < 14000:
                        continue
                    save(status, dict(state='evaluating', arm=arm, gpu=gpu, questions_remaining=872))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4',
                               MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
                    with log_path.open('x') as log:
                        completed = subprocess.run([sys.executable, '-u', str(root/'eval_manifest.py'),
                            '--work', str(work), '--arm', arm, '--output', str(out)], env=env,
                            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                    if completed.returncode != 0:
                        try:
                            archived = archive_loader_oom()
                        except AssertionError:
                            save(status, dict(state='failed', arm=arm, gpu=gpu, log=str(log_path)))
                            raise
                        if not archived:
                            save(status, dict(state='failed', arm=arm, gpu=gpu, log=str(log_path)))
                            completed.check_returncode()
                        cooldown[gpu] = time.monotonic() + 300
                        continue
                    assert (out / 'done.json').exists()
                    break
            if not (out / 'done.json').exists():
                time.sleep(45)
    scores,_=merge(arm,pilot/'out',out)
    save(work/'merged-scores.json',dict(questions=1000,official_score_percent=100*np.mean([scores[i]['score'] for i in q])))
merged={arm:merge(arm,screen/f'draw2-seed4-{arm}'/'out',eval_root[arm]/'out') for arm in arms}
for i in q:
    assert merged['mean'][1][i]['inputs']==merged['bt25'][1][i]['inputs']==merged['author'][1][i]['inputs']
point={arm:100*np.mean([r[0][i]['score'] for i in q]) for arm,r in merged.items()}
clusters={}
for i,img in zip(q,full_plan['image_ids']):
    clusters.setdefault(img,[]).append(merged['bt25'][0][i]['score']-merged['mean'][0][i]['score'])
sums=np.array([sum(v) for v in clusters.values()])
counts=np.array([len(v) for v in clusters.values()])
rng=np.random.default_rng(20261213)
stat=[]
for _ in range(50):
    ix=rng.integers(len(counts),size=(200,len(counts)))
    stat.extend(100*sums[ix].sum(1)/counts[ix].sum(1))
result=dict(state='complete',questions=1000,images=len(clusters),scores=point,
            bt25_minus_mean=point['bt25']-point['mean'],ci95=np.quantile(stat,[.025,.975]).tolist(),
            bootstrap_resamples=10000,identical_inputs=True)
save(status,result)
save(root/'result.json',result)
