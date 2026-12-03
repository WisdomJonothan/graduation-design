"""Lease bounded free memory beside our RTN control, then verify and train grouped A4."""

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

STAGE = Path(__file__).resolve().parent
PROJECT = Path.home()/"masquant-repro"
LOCKS = STAGE.parent/"masquant-full-groups-20261201"
RTN = STAGE.parent/"masquant-rtn-group64-20261203"
PYTHON = PROJECT/".venv-fa312/bin/python"


def save(name, data):
    path = STAGE/name
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(path)


def query(gpu, fields, kind="gpu"):
    return subprocess.check_output(["nvidia-smi","-i",str(gpu),f"--query-{kind}={fields}",
                                    "--format=csv,noheader,nounits"],text=True).strip()


def bounded_rtn_peer():
    pids = query(2,"pid","compute-apps").splitlines()
    if len(pids) != 1:
        return None
    pid = int(pids[0])
    process = Path("/proc")/str(pid)
    try:
        args = process.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
        if process.stat().st_uid != os.getuid() or str(RTN/"rtn_group64.py") not in args:
            return None
        cap = int(args[args.index("--gpu-cap-mib")+1]) if "--gpu-cap-mib" in args else int(args[args.index("--cap-mib")+1])
    except (FileNotFoundError,ValueError,IndexError):
        return None
    free,total = map(int,query(2,"memory.free,memory.total").split(","))
    if cap > 12800 or free < 10240 or cap+8192 > total-2048:
        return None
    return {"gpu":2,"peer_pid":pid,"peer_command":args,"peer_cap_mib":cap,
            "training_cap_mib":8192,"free_before_mib":free,"total_mib":total}


def phase(phase_name,gpu,lease):
    env = {**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"TMPDIR":str(STAGE/"tmp"),
           "OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","HF_HUB_OFFLINE":"1"}
    command = [str(PYTHON),"-u",str(STAGE/"launch_train_contiguous64.py"),"--phase",phase_name]
    with (STAGE/f"{phase_name}-launcher.log").open("x") as log:
        process = subprocess.Popen(command,cwd=STAGE,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lease.fileno(),))
        save("resource-status.json",{"phase":phase_name,"gpu":gpu,"pid":process.pid,"time":time.strftime("%F %T")})
        while process.poll() is None:
            free = int(query(gpu,"memory.free"))
            if free < 1536:
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
                save("resource-stop.json",{"phase":phase_name,"free_mib":free,"terminated_own_group":process.pid})
                raise RuntimeError("Own calibration stopped to preserve shared GPU reserve")
            time.sleep(2)
        if process.returncode:
            raise RuntimeError(f"Calibration {phase_name} failed; preserved launcher and attempt logs")
    done = json.loads((STAGE/f"{phase_name}-done.json").read_text())
    assert done["verified"] and done["returncode"] == 0
    return done


def main():
    assert STAGE.name == "masquant-train-group64-20261203"
    (STAGE/"tmp").mkdir(exist_ok=True)
    with (STAGE/"queue.lock").open("a") as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (STAGE/"preparation.log").open("x") as output:
            subprocess.run([str(PYTHON),"-u",str(STAGE/"launch_train_contiguous64.py"),"--prepare-only"],
                           cwd=STAGE,env={**os.environ,"CUDA_VISIBLE_DEVICES":""},stdout=output,
                           stderr=subprocess.STDOUT,check=True)
        while True:
            with (LOCKS/"gpu-2-groupcalib-extra.lock").open("a") as lease:
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(5)
                    continue
                admission = bounded_rtn_peer()
                if admission:
                    save("resource-admission.json",{**admission,"time":time.strftime("%F %T")})
                    phase("smoke",2,lease)
                    phase("full",2,lease)
                    save("resource-status.json",{"phase":"training complete; matching CMC pending","time":time.strftime("%F %T")})
                    return
            # After RTN finishes, a completely clear GPU can take the same bounded training.
            for gpu in (2,1,0,3):
                with (LOCKS/f"gpu-{gpu}.lock").open("a") as lease:
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if query(gpu,"pid","compute-apps") or int(query(gpu,"memory.free"))<10240:
                        continue
                    save("resource-admission.json",{"gpu":gpu,"peer_pid":None,"training_cap_mib":8192,
                                                    "time":time.strftime("%F %T")})
                    phase("smoke",gpu,lease)
                    phase("full",gpu,lease)
                    save("resource-status.json",{"phase":"training complete; matching CMC pending","time":time.strftime("%F %T")})
                    return
            save("resource-status.json",{"phase":"waiting for bounded RTN peer or clear GPU","time":time.strftime("%F %T")})
            time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("queue-failure.json",{"error":repr(error),"time":time.strftime("%F %T")})
        raise
