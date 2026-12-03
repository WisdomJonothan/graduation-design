from pathlib import Path
import torch,json,statistics,hashlib,tarfile
root=Path('.');out={}
basepath=next(Path('results/w4a4-work/training').rglob('mas_parameters.pth'));base=torch.load(basepath,map_location='cpu',weights_only=True)
for mode in ['baseline','detached']:
 w=Path(f'results/a4-short32-{mode}-20261118');e=Path(f'results/author-textvqa-w4a4-short32-{mode}-16')
 rows=json.loads((w/'training.json').read_text());p=torch.load(w/'mas_parameters.pth',map_location='cpu',weights_only=True)
 changes={str(i):[k for k in base[i] if not torch.equal(base[i][k],p[i][k])] for i in base}
 pred=[json.loads(l) for l in (e/'predictions.jsonl').read_text().splitlines()];lens=[json.loads(l)['generated_tokens'] for l in (e/'generation_lengths.jsonl').read_text().splitlines()]
 out[mode]={'steps':len(rows),'loss_first16_mean':statistics.mean(x['loss_before_step'] for x in rows[:16]),'loss_last16_mean':statistics.mean(x['loss_before_step'] for x in rows[16:]),'loss_last':rows[-1]['loss_before_step'],'changed_blocks':[i for i,v in changes.items() if v],'changed_scale_count':sum(len(v) for v in changes.values()),'predictions':len(pred),'failures':sum(x['failure'] is not None for x in pred),'lengths':lens,'score':json.loads((e/'summary.json').read_text())['results'],'base_sha256':json.loads((w/'manifest.json').read_text())['base_sha256']}
 assert [i for i,v in changes.items() if v]==['1']
 print(mode,json.dumps(out[mode],ensure_ascii=False))
Path('results/a4-short32-audit-20261118.json').write_text(json.dumps(out,indent=2))
p=Path('a4-short32-results-20261118.tar.gz')
with tarfile.open(p,'w:gz') as t:
 for mode in ['baseline','detached']:
  w=Path(f'results/a4-short32-{mode}-20261118')
  for name in ['training.json','manifest.json','completed.json','mas_parameters.pth','generation.log','instrumented_training.py']:t.add(w/name)
  t.add(Path(f'results/author-textvqa-w4a4-short32-{mode}-16'))
  t.add(Path(f'results/a4-short32-{mode}-train.log'))
 for f in ['results/a4-short32-all.log','results/a4-short32-all-completed.txt','results/a4-short32-audit-20261118.json','train_range_control.py','run_short32_all.sh','run_short32_train.sh','eval_short32_baseline.py','eval_short32_detached.py','audit_short32.py']:t.add(f)
print('ARCHIVE',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
