"""Incrementally archive completed W4A8 equal-loss evaluations and their inputs."""
from getpass import getpass
import hashlib
from pathlib import Path
import posixpath
import shlex
import time
import paramiko

ARCHIVE = Path('D:/MASQuant复现/results/server-author/20261201归档/W4A8等权损失')
WORK = '/homeB/wujiaheng/masquant-w4a8-eq-20261201'
RESULTS = '/homeC/wujiaheng/masquant-repro/results'
TASKS = {'ocr': ('author-w4a8-continuation-full','author-w4a8-eq1-20261201-full'),
         'text': ('author-textvqa-w4a8-full','author-textvqa-eq1-w4a8-full')}


def copy(ssh, ftp, remote, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    _, stdout, _ = ssh.exec_command('sha256sum '+shlex.quote(remote))
    digest = stdout.read().decode().split()[0]
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==digest:
        return
    tmp = dest.with_suffix(dest.suffix+'.partial')
    ftp.get(remote,str(tmp))
    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest, remote
    tmp.replace(dest)


def sync(ssh):
    with ssh.open_sftp() as ftp:
        files = set(ftp.listdir(WORK))
        metadata = ['train.log','inputs.sha256','config_verified.json','config_check.py',
                    'loss.patch','scale_diff.json','scale_diff.py','calibration.tgz',
                    'eq1-setup.tgz','run.sh','parallel_textvqa.sh','eval_textvqa.py',
                    'audit.py','verbosity.py','paired_bootstrap.py']
        for name in metadata:
            copy(ssh,ftp,WORK+'/'+name,ARCHIVE/name)
        for task,pair in TASKS.items():
            audit='paired-'+task+'.json'
            if audit not in files:
                continue
            for dirname in pair:
                for name in ('summary.json','samples.json','predictions.jsonl','failures.jsonl'):
                    copy(ssh,ftp,posixpath.join(RESULTS,dirname,name),ARCHIVE/dirname/name)
            log='ocr.log' if task=='ocr' else 'parallel_textvqa.log'
            copy(ssh,ftp,WORK+'/'+log,ARCHIVE/log)
            copy(ssh,ftp,WORK+'/'+audit,ARCHIVE/audit)
        return all('paired-'+task+'.json' in files for task in TASKS)


if __name__=='__main__':
    password=getpass('SSH password: ')
    while True:
        try:
            with paramiko.SSHClient() as ssh:
                ssh.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
                ssh.connect('SERVER_ADDRESS',username='wujiaheng',password=password,timeout=12,
                            look_for_keys=False,allow_agent=False)
                if sync(ssh):
                    print('Both tasks archived',flush=True)
                    break
        except (EOFError,OSError,paramiko.SSHException) as err:
            print(type(err).__name__,flush=True)
        time.sleep(55)
