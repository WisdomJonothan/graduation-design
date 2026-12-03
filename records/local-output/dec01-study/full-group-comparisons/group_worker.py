import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

project = Path.home() / "masquant-repro"
root = Path(__file__).resolve().parent
prior = Path("/homeB/wujiaheng/masquant-full-w4a4-20261201")
pilot = Path("/homeB/wujiaheng/masquant-replication128-20261201")
python = project / ".venv-fa312/bin/python"
methods = ["calA8-group64", "calA8-shared", "calA8-modal"]
plans = ["ocrbench-plan.json"] + [f"text-part{i}-plan.json" for i in range(4)]

def read(path):
    return json.loads(path.read_text())

def register():
    parts = [read(prior / name)["original_doc_ids"] for name in plans]
    assert parts[0] == list(range(1000))
    assert [i for part in parts[1:] for i in part] == list(range(5000))
    assert all(len(part) == 1250 for part in parts[1:])
    scores = read(pilot / "group128-paired-audit.json")
    assert scores["questions"] == 128
    for method in methods:
        assert scores["scores"][method]["failures"] == 0
        assert scores["scores"][method]["score"] > 0
    sources = [prior / name for name in plans] + [
        Path("/homeB/wujiaheng/masquant-group64-20261201/mapping.pt"),
        project / "extended_textvqa.py", project / "run_group_a4.py",
        project / "group_a4.py", project / "textvqa_by_manifest.py", project / "ocr_full_candidate.py",
    ]
    return {"sha256": {str(s): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
            "tasks": [{"name": method + "-" + plan.split("-plan")[0], "method": method,
                       "plan": plan, "count": len(ids), "task": "ocrbench" if i==0 else "textvqa"}
                      for i, (ids,plan) in enumerate(zip(parts,plans)) for method in methods]}

def idle(gpu):
    def query(arg):
        return subprocess.check_output(["nvidia-smi","-i",str(gpu),arg,"--format=csv,noheader,nounits"],text=True).strip()
    return not query("--query-compute-apps=pid") and int(query("--query-gpu=memory.free")) > 22000

def verify(target, task):
    summary = read(target / "summary.json")
    assert read(target / "evaluation-plan.json") == read(prior / task["plan"])
    assert read(target / "group_manifest.json")["variant"] == task["method"].removeprefix("calA8-")
    predictions = [json.loads(line) for line in (target/"predictions.jsonl").read_text().splitlines()]
    assert sorted(p["doc_id"] for p in predictions)==list(range(task["count"]))
    if task["task"] == "textvqa":
        scores = [json.loads(line) for line in (target/"per_question_scores.jsonl").read_text().splitlines()]
        assert [r["original_doc_id"] for r in scores] == read(prior/task["plan"])["original_doc_ids"]
        assert abs(sum(r["score"] for r in scores)/len(scores) - summary["results"]["textvqa_val"]["exact_match,none"])<1e-8
    return sum(p.get("failure") is not None for p in predictions)

def claim(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False

def execute(task,gpu):
    label = task["name"]
    if (root / (label+".done")).exists(): return
    with (root/(label+".lock")).open("a") as lock:
        if not claim(lock) or (root/(label+".done")).exists(): return
        for i in range(1,3):
            target=root/(label+f".try{i}")
            if (target/"summary.json").is_file():
                count=verify(target,task)
                (root/(label+".done")).write_text(json.dumps({"target":str(target),"failures":count}))
                return
            runlog=root/(label+f".try{i}.log")
            if runlog.exists(): continue
            if not idle(gpu): return
            env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"PYTHONUNBUFFERED":"1","HF_HOME":str(project/".hf"),
                 "HF_DATASETS_CACHE":str(root/"datasets-cache"),"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}
            command=[str(python),str(project/"extended_textvqa.py"),"--method",task["method"],"--plan",str(prior/task["plan"]),
                     "--task",task["task"],"--output",str(target)]
            print(time.strftime("%F %T"),label,gpu,i,flush=True)
            with runlog.open("x") as log:
                result=subprocess.run(command,env=env,cwd=project,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode==0:
                count=verify(target,task)
                (root/(label+".done")).write_text(json.dumps({"target":str(target),"failures":count}))
            return
        (root/(label+".failed")).write_text("Two attempts recorded. Check logs before selecting a fresh retry.\n")

def main():
    args=argparse.ArgumentParser()
    args.add_argument("--register",action="store_true")
    args.add_argument("--gpu",type=int)
    args.add_argument("--prior",type=int)
    args=args.parse_args()
    registered=register()
    manifest=root/"registered.json"
    if args.register:
        with manifest.open("x") as dst: json.dump(registered,dst,indent=2)
        print(len(registered["tasks"]),flush=True)
        return
    assert registered==read(manifest)
    with (root/f"worker-{args.gpu}.lock").open("a") as worker:
        if not claim(worker): return
        while Path(f"/proc/{args.prior}").exists(): time.sleep(30)
        while True:
            outstanding=[t for t in registered["tasks"] if not any((root/(t["name"]+suffix)).exists() for suffix in (".done",".failed"))]
            if not outstanding: return
            with (root/f"gpu-{args.gpu}.lock").open("a") as guard:
                if claim(guard) and idle(args.gpu):
                    for task in outstanding:
                        execute(task,args.gpu)
                        if not idle(args.gpu): break
            time.sleep(30)

if __name__=="__main__":
    main()
