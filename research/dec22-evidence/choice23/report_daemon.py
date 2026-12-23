from pathlib import Path as P
import subprocess as sp, time, os, sys, fcntl, json, datetime
os.chdir(P(__file__).resolve().parent)
w=open('analysis.lock','a')
fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
last=None
deadline=time.monotonic()+17*3600
while time.monotonic()<deadline and not P('STOP').exists() and not P('../STOP').exists():
 names=['-'.join(x.split()) for x in P('jobs.txt').read_text().splitlines() if x.strip() and not x.startswith('#')]
 done=[n for n in names if (P(n)/'done.json').is_file()]
 failed=[n for n in names if P(n+'.failed').is_file()]
 sets=sorted(p.parent.name for p in P('.').glob('trace-small-*/hard_done.json'))
 v=(done,failed,sets)
 if v!=last:
  print(datetime.datetime.now(),len(done),len(failed),len(sets),flush=True)
  ret=[sp.run([sys.executable,k]).returncode for k in ['ab_report.py','trace_report.py']]
  d=dict(completed=done,failed=failed,foils=sets,planned=len(names),reports_ok=not any(ret))
  p=P('status.tmp');p.write_text(json.dumps(d,indent=2));p.replace('status.json')
  if all(r==0 for r in ret):last=v
 if len(failed)>=2 or len(done)+len(failed)==len(names):break
 time.sleep(30)
