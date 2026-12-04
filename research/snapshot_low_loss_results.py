"""Freeze two completed full evaluations and the next registered loss controls."""
from pathlib import Path
import hashlib
import json
import time

BASE=Path('/homeB/wujiaheng')
DEST=BASE/'masquant-factorial-20261204/archive-low-loss-complete'
TYPES={'.json','.jsonl','.py','.log','.txt','.sha256'}
rows=[]


def add(p,label):
    if not p.is_file() or p.suffix not in TYPES:return
    q=DEST/label;q.parent.mkdir(parents=True,exist_ok=True);data=p.read_bytes();q.write_bytes(data)
    rows.append({'source':str(p),'remote':str(q),'relative':label,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})


def tree(p,prefix):
    for f in p.rglob('*'):
        rel=f.relative_to(p)
        if any(s in ['loader','__pycache__'] or s.startswith('tmp') for s in rel.parts):continue
        add(f,prefix+'/'+str(rel))


def main():
    assert not DEST.exists();DEST.mkdir()
    for name,analysis in [('masquant-author-loss-modal-full-20261204','loss-ablation-paired.json'),('masquant-normalized-modal-low-full-20261204','low-budget-paired.json')]:
        w=BASE/name;result=json.loads((w/'full-results.json').read_text());paired=json.loads((w/analysis).read_text());assert result['verified'] and paired['verified']
        old=json.loads((w/'status.json').read_text());assert len(old['complete'])==12 and not old['failed']
        (w/'status-before-final-audit.json').write_text(json.dumps(old,indent=2)+'\n');old.update(phase='all partitions, official aggregation and paired audit verified',verified_questions=6000,verified_at=time.strftime('%F %T'));temp=w/'status.final.partial';temp.write_text(json.dumps(old,indent=2)+'\n');temp.replace(w/'status.json')
        for p in w.iterdir():add(p,name+'/'+p.name)
        for folder in ['fit','plans','sources']:
            if (w/folder).exists():tree(w/folder,name+'/'+folder)
        for attempt in (w/'attempts').iterdir():
            for p in attempt.iterdir():add(p,name+'/attempts/'+attempt.name+'/'+p.name)
            if (attempt/'results').exists():tree(attempt/'results',name+'/attempts/'+attempt.name+'/results')
    for name in ['masquant-author-loss-modal-low-full-20261204','masquant-author-loss-docvqa-20261204']:
        w=BASE/name
        for p in w.iterdir():
            if p.name not in ['status.json','queue-status.json'] and p.suffix!='.log':add(p,name+'/'+p.name)
        for folder in ['fit','plans','sources']:
            if (w/folder).exists():tree(w/folder,name+'/'+folder)
    for name in ['gpu-reservations.json','gpu-2-reservation-active.json','hold_gpu2_for_others.py']:add(BASE/'masquant-full-groups-20261201'/name,'resource-policy/'+name)
    f=DEST/'archive-manifest.json';f.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps({'manifest':str(f),'files':len(rows),'bytes':sum(r['bytes'] for r in rows)}),flush=True)


if __name__=='__main__':main()
