"""After verified grouped-A4 training, build its own CMC and run the two frozen pilots."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

STAGE = Path(__file__).resolve().parent
PROJECT = Path.home()/"masquant-repro"
PYTHON = PROJECT/".venv-fa312/bin/python"
LOCKS = STAGE.parent/"masquant-full-groups-20261201"


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    path = STAGE/name
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data,indent=2)+"\n")
    temporary.replace(path)


def query(gpu, field, kind="gpu"):
    return subprocess.check_output(["nvidia-smi","-i",str(gpu),f"--query-{kind}={field}",
                                    "--format=csv,noheader,nounits"],text=True).strip()


def clear(gpu, minimum):
    return not query(gpu,"pid","compute-apps") and int(query(gpu,"memory.free")) >= minimum


def command(script, *args):
    return [str(PYTHON),"-u",str(STAGE/script),*map(str,args)]


def env(gpu=None):
    return {**os.environ,"CUDA_VISIBLE_DEVICES":"" if gpu is None else str(gpu),
            "HF_HOME":str(PROJECT/".hf"),"HF_HUB_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
            "TMPDIR":str(STAGE/"tmp"),"OMP_NUM_THREADS":"6","MKL_NUM_THREADS":"6",
            "PYTORCH_ALLOC_CONF":"expandable_segments:True"}


def main():
    assert STAGE.name == "masquant-train-group64-20261203"
    with (STAGE/"postprocess-controller.lock").open("a") as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (STAGE/"full-done.json").exists():
            if (STAGE/"queue-failure.json").exists():
                raise RuntimeError("Review the preserved calibration failure before postprocessing")
            save("postprocess-status.json",{"phase":"waiting for verified full group64 training","time":time.strftime("%F %T")})
            time.sleep(20)
        full = read(STAGE/"full-done.json")
        assert full["verified"] and full["actual_adamw_steps"] == 9216
        with (STAGE/"cmc-preflight.log").open("x") as output:
            subprocess.run(command("build_train_contiguous64_cmc.py","--check-only"),env=env(),cwd=STAGE,
                           stdout=output,stderr=subprocess.STDOUT,check=True)
        attempt = 0
        while not (STAGE/"contiguous64-cmc-done.json").exists():
            launched = False
            for gpu in (2,1,0,3):
                if not clear(gpu,22500):
                    continue
                # The builder takes the primary lock internally after its CPU preflight.
                attempt += 1
                logfile = STAGE/f"cmc-build-launch-{attempt:03d}.log"
                save("postprocess-status.json",{"phase":"building fresh author white and CMC","gpu":gpu,"time":time.strftime("%F %T")})
                with logfile.open("x") as output:
                    status = subprocess.run(command("build_train_contiguous64_cmc.py","--build","--gpu",gpu),
                                            env=env(),cwd=STAGE,stdout=output,stderr=subprocess.STDOUT).returncode
                launched = True
                if status:
                    text = logfile.read_text(errors="replace")
                    if "BlockingIOError" not in text and "has compute clients; use a clear GPU" not in text:
                        raise RuntimeError(f"Matching CMC build failed; inspect {logfile}")
                    save("last-resource-contention.json",{"gpu":gpu,"log":str(logfile),"time":time.strftime("%F %T")})
                break
            if not launched:
                save("postprocess-status.json",{"phase":"waiting for a clear GPU for fresh CMC","time":time.strftime("%F %T")})
            time.sleep(5)
        with (STAGE/"evaluation-prepare.log").open("x") as output:
            subprocess.run(command("eval_train_contiguous64_128.py","prepare"),env=env(),cwd=STAGE,
                           stdout=output,stderr=subprocess.STDOUT,check=True)
        arms = {"pilot-r02":".2","pilot-r005":".05"}
        active, failed = {}, []
        while True:
            for name,(process,lease,log,gpu) in list(active.items()):
                if process.poll() is not None:
                    log.close()
                    lease.close()
                    del active[name]
                    if process.returncode or not (STAGE/name/"contiguous64-eval-done.json").exists():
                        failed.append(name)
            pending = [name for name in arms if name not in active and name not in failed
                       and not (STAGE/name/"contiguous64-eval-done.json").exists()]
            if not pending and not active:
                break
            for name in pending:
                if (STAGE/name).exists():
                    raise RuntimeError(f"Incomplete pilot directory needs review: {name}")
                for gpu in (2,1,0,3):
                    lease = (LOCKS/f"gpu-{gpu}.lock").open("a")
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    if not clear(gpu,15300):
                        lease.close()
                        continue
                    log = (STAGE/f"{name}-evaluation.log").open("x")
                    cmd = command("eval_train_contiguous64_128.py","eval","--rank",arms[name],
                                  "--output",STAGE/name,"--gpu-cap-mib","12800")
                    process = subprocess.Popen(cmd,cwd=STAGE,env=env(gpu),stdin=subprocess.DEVNULL,
                                               stdout=log,stderr=subprocess.STDOUT,
                                               pass_fds=(lease.fileno(),controller.fileno()))
                    active[name] = process,lease,log,gpu
                    break
            save("postprocess-status.json",{"phase":"pilot evaluation","failed":failed,
                  "active":{name:{"pid":p[0].pid,"gpu":p[3]} for name,p in active.items()},"time":time.strftime("%F %T")})
            time.sleep(5)
        if failed:
            raise RuntimeError(f"Preserved pilot failures: {failed}")
        save("calibration-pilots.json",{name:read(STAGE/name/"contiguous64-eval-done.json") for name in arms})
        save("postprocess-status.json",{"phase":"two pilots complete; matched historical comparison pending","time":time.strftime("%F %T")})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("postprocess-failure.json",{"error":repr(error),"time":time.strftime("%F %T")})
        raise
