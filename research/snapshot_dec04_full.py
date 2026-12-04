"""Freeze completed full outputs before transferring them to the local archive."""
from pathlib import Path
import hashlib
import json
import shutil

BASE=Path('/homeB/wujiaheng')
DEST=BASE/'masquant-factorial-20261204/archive-full-verified'
TEXT={'.json','.jsonl','.txt','.log','.py','.sha256'}
rows=[]


def add(source,target):
    if not source.is_file() or source.suffix not in TEXT:return
    destination=DEST/target;destination.parent.mkdir(parents=True,exist_ok=True)
    data=source.read_bytes();destination.write_bytes(data)
    rows.append({'source':str(source),'remote':str(destination),'relative':target,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})


def tree(source,prefix):
    for p in source.rglob('*'):
        relative=p.relative_to(source)
        if any(part in ['loader','__pycache__','results'] or part.startswith('tmp') for part in relative.parts[:-1]):continue
        add(p,prefix+'/'+relative.as_posix())


def main():
    assert not DEST.exists();DEST.mkdir()
    full=BASE/'masquant-normalized-modal-full-20261204'
    assert json.loads((full/'full-results.json').read_text())['verified'] and json.loads((full/'full-paired.json').read_text())['verified']
    for p in full.iterdir():add(p,full.name+'/'+p.name)
    for folder in ['fit','plans']:tree(full/folder,full.name+'/'+folder)
    for p in (full/'attempts').iterdir():
        for f in p.iterdir():add(f,full.name+'/attempts/'+p.name+'/'+f.name)
        tree(p/'results',full.name+'/attempts/'+p.name+'/results')
    doc=BASE/'masquant-normalized-docvqa-20261204'
    for p in doc.iterdir():
        if p.name not in ['queue-status.json','queue.log','queue-resume.log']:add(p,doc.name+'/'+p.name)
    add(doc/'data/plan.json',doc.name+'/data/plan.json')
    for p in (doc/'attempts').iterdir():
        done=p/'results/done.json'
        if done.exists() and json.loads(done.read_text()).get('verified'):
            for f in p.iterdir():add(f,doc.name+'/attempts/'+p.name+'/'+f.name)
            tree(p/'results',doc.name+'/attempts/'+p.name+'/results')
    ablation=BASE/'masquant-author-loss-modal-full-20261204'
    for p in ablation.iterdir():
        if p.name not in ['status.json','queue.log'] and not p.name.endswith('.py.log'):add(p,ablation.name+'/'+p.name)
    for folder in ['fit','plans']:tree(ablation/folder,ablation.name+'/'+folder)
    output=DEST/'archive-manifest.json';output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps({'manifest':str(output),'files':len(rows),'bytes':sum(r['bytes'] for r in rows)}),flush=True)


if __name__=='__main__':main()
