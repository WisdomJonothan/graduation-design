"""Derive loaders from real_probe and reuse the same GPU reservation protocol."""
from pathlib import Path as P
def get(name):return P(name).read_text(encoding='utf-8-sig')
def emit(name,s):
    compile(s,name,'exec')
    P(name).write_text(s,encoding='utf8')
s=get('real_probe.py')
s=s[:s.index(' results=[];start=')]+get('prefix_body.txt')+s[s.index("\nif opt.arm in ('bf','split','splitbf'):"):]
emit('prefix_probe.py',s)
q=get('retest_queue.py').replace("P('retest22')","P('prefix22')").replace('retest-worker','prefix-worker').replace("key.split('-')[0]+'_probe.py'","'prefix_probe.py'")
q=q[:q.index('def jobs():')]+"""def jobs():
 for name in ('bf','splitbf','mas','mas2','split'):yield name,name,-1
def teacher(arm):
 return 'splitbf' if arm.startswith('split') else 'bf'
def terminal(arm):
 return done(arm) or (out/(arm+'.failed')).exists() or (out/(teacher(arm)+'.failed')).exists()
def ready():
 previous=[P('scan22',case+'-L'+str(j)) for case,j in read(P('scan_jobs.json'))]
 previous += [P('retest22',case+'-'+name) for case in ['small','real'] for name in ['base','L0','L35']]
 return P('pilot32/dev.json').exists() and all(d.exists() or d.with_suffix('.failed').exists() for d in previous)
"""+q[q.index('def free():'):]
q=q.replace('   if done(key)', '''   if teacher(arm)!=arm and not done(teacher(arm)):continue
   if done(key)''')
q=q.replace("if all(done(k) or (out/(k+'.failed')).exists() for k,a,j in jobs()):break","if all(terminal(k) for k,a,j in jobs()):break")
emit('prefix_queue.py',q)
