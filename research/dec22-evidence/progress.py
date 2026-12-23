from pathlib import Path as P
import json,os
os.chdir(P(__file__).resolve().parent)
def read(p):return json.loads(P(p).read_text())
def show(root,keys):
 for name in keys:
  path=P(root)/name;d=path/'done.json';f=path/'rows.jsonl'
  if (P(root)/(name+'.failed')).exists():state='failed, inspect log'
  elif d.exists():
   a=read(d)['all']
   state='done | pairs %d/%d | both preferences correct %d/%d'%(round(a['n']*a['pair']/100),a['n'],round(a['n']*a['sign']/100),a['n'])
  elif f.exists():state=str(len(f.read_text().splitlines()))+'/64 in progress'
  elif path.exists() or (P(root)/(name+'.log')).exists():state='loading or incomplete'
  else:state='queued'
  print(f'{root}/{name:12s} {state}')
show('runs',['bf','mas','mas2','splitbf','split'])
show('real_runs',['bf','mas','splitbf','split'])
if P('layers.json').exists():
 print('Restoration plan',read('layers.json'))
 show('runs',[k+'-L'+str(i) for k,i in read('layers.json')])
if P('challenge.json').exists():
 show('small_runs',read('challenge.json'))
 if P('small_status.json').exists():print(read('small_status.json'))

