from pathlib import Path as P
def put(name,s):
 compile(s,name,'exec')
 P(name).write_text(s,encoding='utf-8')
def get(n):return P(n).read_text(encoding='utf-8-sig')
s=get('prepare.py').replace("P('cache')","P('small')").replace("processor=AutoProcessor.from_pretrained(model,local_files_only=True)","processor=AutoProcessor.from_pretrained(model,local_files_only=True,use_fast=False,min_pixels=3136,max_pixels=168*112)")
s=s.replace("  batch[k]=b","  assert (b['input_ids']==151655).sum()==24\n  batch[k]=b")
put('small_prepare.py',s)
s=get('probe.py').replace("P('cache/dev.json')","P('small/dev.json')").replace("HOME/'cache'/","HOME/'small'/")
s=s.replace("if opt.arm in ('bf','splitbf') and sum(x['pair'] for x in results)<5:","if opt.arm in ('bf','splitbf') and sum(x['pair'] for x in results)<0:")
a=s.index("   if opt.arm in");b=s.index('  if (i+1)',a)
s=s[:a]+s[b:]
put('small_probe.py',s)
s=get('dispatch.py').replace("P('runs')","P('small_runs')").replace("'probe.py'","'small_probe.py'").replace("'worker'+gpu","'smallworker'+gpu")
a=s.index(' for arm in');b=s.index('def free()')
s=s[:a]+""" if not P('challenge.json').exists():return
 for arm in read(P('challenge.json')):
  if arm in ('mas','split'):
   ref='bf' if arm=='mas' else 'splitbf'
   if not done(ref) or read(out/ref/'done.json')['all']['pair']<80:continue
  yield arm,arm,-1
"""+s[b:]
s=s.replace("if P('layers.json').exists() and all(done(k) or (out/(k+'.failed')).exists() for k,a,j in jobs()):break","if P('challenge.json').exists() and all(done(k) or (out/(k+'.failed')).exists() for k,a,j in jobs()):break")
put('small_queue.py',s)
