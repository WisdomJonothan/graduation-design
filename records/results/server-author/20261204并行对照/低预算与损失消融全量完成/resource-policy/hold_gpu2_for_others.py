from pathlib import Path
import fcntl,time,json,os
p=Path(__file__).resolve().parent
f=(p/'gpu-2.lock').open('a')
fcntl.flock(f,fcntl.LOCK_EX)
(p/'gpu-2-reservation-active.json').write_text(json.dumps({'pid':os.getpid(),'purpose':'Keep our schedulers off GPU2; no CUDA context','active':True})+'\n')
while True:time.sleep(30)
