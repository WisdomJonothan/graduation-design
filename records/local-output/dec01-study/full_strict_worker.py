"""Distribute the fixed, full original-granularity W4A4 evaluation across free cards."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

project=Path.home()/"masquant-repro"
artifacts=Path("/homeB/wujiaheng/masquant-full-w4a4-20261201")
replication=Path("/homeB/wujiaheng/masquant-replication128-20261201")
method="rotate-calA4-bound7"
gpu=int(sys.argv[1])
marker=Path(sys.argv[2]) if len(sys.argv)>2 else None
python=project/".venv-fa312/bin/python"
def untouched_gpu():
    q=subprocess.run(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True)
    free=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return not q.stdout.strip() and int(free.strip())>22000

while marker and not marker.is_file():
    time.sleep(25)
pilot=replication/method
while not (pilot/"summary.json").is_file():
    time.sleep(25)
scores=[json.loads(line)["score"] for line in (pilot/"per_question_scores.jsonl").read_text().splitlines()]
assert len(scores)==128
if sum(s>0 for s in scores)<2:
    print("No replicated recovery across multiple images; keep the small-sample record.",flush=True)
    sys.exit(0)

env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"PYTHONUNBUFFERED":"1","HF_HOME":str(project/".hf"),
     "PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","HF_DATASETS_CACHE":str(artifacts/"datasets-cache")}
tasks=[("strict-ocr1000","ocrbench","ocrbench-plan.json")]
tasks += [(f"strict-text-part{i}","textvqa",f"text-part{i}-plan.json") for i in range(4)]
tasks += [("strict-science4241","scienceqa","scienceqa-plan.json")]
for label,task,plan in tasks:
    target=artifacts/label
    success=target/"summary.json"
    if success.is_file():
        continue
    # Checking device ownership precedes claiming a task or opening its model.
    while not untouched_gpu():
        if all((artifacts/name/"summary.json").is_file() for name,_,_ in tasks):
            sys.exit(0)
        time.sleep(25)
    with (artifacts/(label+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        if success.is_file() or target.exists():
            continue
        print("Starting",label,"GPU",gpu,flush=True)
        command=[str(python),str(project/"extended_textvqa.py"),"--method",method,"--task",task,
                 "--plan",str(artifacts/plan),"--output",str(target)]
        with (artifacts/(label+".log")).open("xb") as log:
            status=subprocess.run(command,env=env,cwd=project,stdout=log,stderr=subprocess.STDOUT)
        print("Finished",label,status.returncode,flush=True)
