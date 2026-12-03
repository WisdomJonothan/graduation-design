"""Run the two frozen output-feedback pilots on clear GPUs under the shared leases."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

STAGE = Path(__file__).resolve().parent
PROJECT = Path('/homeC/wujiaheng/masquant-repro')
LOCKS = STAGE.parent / 'masquant-full-groups-20261201'
ARMS = ('feedback', 'original')


def save(name, value):
    p = STAGE / name
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(p)


def clear(gpu):
    prefix = ['nvidia-smi', '-i', str(gpu)]
    clients = subprocess.check_output(prefix + ['--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    free = int(subprocess.check_output(prefix + ['--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    return not clients and free >= 17500


def main():
    assert STAGE.name == 'masquant-output-feedback128-20261203'
    (STAGE / 'tmp').mkdir(exist_ok=True)
    with (STAGE / 'controller.lock').open('a') as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = {n: hashlib.sha256((STAGE / n).read_bytes()).hexdigest()
                  for n in ('eval_feedback128.py', 'feedback_cmc_runtime.py', 'queue_feedback128.py')}
        registered = STAGE / 'registered.json'
        if registered.exists():
            assert json.loads(registered.read_text()) == frozen
        else:
            save('registered.json', frozen)
        active, failed = {}, []
        while True:
            for arm, (proc, lease, log, gpu) in list(active.items()):
                if proc.poll() is None:
                    continue
                log.close()
                lease.close()
                del active[arm]
                marker = STAGE / arm / 'feedback-eval-done.json'
                good = proc.returncode == 0 and marker.exists() and json.loads(marker.read_text()).get('verified')
                save(f'{arm}-exit.json', {'returncode': proc.returncode, 'verified': bool(good), 'time': time.strftime('%F %T')})
                if not good:
                    failed.append(arm)
            pending = [a for a in ARMS if a not in active and a not in failed
                       and not (STAGE / a / 'feedback-eval-done.json').exists()]
            if not pending and not active:
                break
            for arm in pending:
                if (STAGE / arm).exists():
                    raise RuntimeError(f'Preserved incomplete output needs review: {arm}')
                for gpu in (1, 2, 3, 0):
                    lease = (LOCKS / f'gpu-{gpu}.lock').open('a')
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    if not clear(gpu):
                        lease.close()
                        continue
                    log = (STAGE / f'{arm}.log').open('x')
                    cmd = [str(PROJECT / '.venv-fa312/bin/python'), '-u', str(STAGE / 'eval_feedback128.py'),
                           '--stage', str(STAGE), '--root', str(PROJECT), '--arm', arm,
                           '--output', str(STAGE / arm), '--gpu-cap-mib', '15000']
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(PROJECT / '.hf'),
                               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TMPDIR=str(STAGE / 'tmp'),
                               OMP_NUM_THREADS='6', MKL_NUM_THREADS='6', PYTORCH_ALLOC_CONF='expandable_segments:True')
                    proc = subprocess.Popen(cmd, cwd=STAGE, env=env, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT,
                                            pass_fds=(controller.fileno(), lease.fileno()))
                    active[arm] = proc, lease, log, gpu
                    break
            save('status.json', {'phase': 'running', 'active': {a: {'pid': p[0].pid, 'gpu': p[3]} for a, p in active.items()},
                                'failed': failed, 'updated': time.strftime('%F %T')})
            time.sleep(5 if active else 20)
        save('status.json', {'phase': 'review required' if failed else 'two pilots complete; paired audit pending',
                            'failed': failed, 'updated': time.strftime('%F %T')})


if __name__ == '__main__':
    main()
