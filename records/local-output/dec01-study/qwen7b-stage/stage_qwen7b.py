"""CPU-only conditional official download, resumable SFTP, complete hash verification."""
import getpass, hashlib, json, os, shutil, struct, time
from pathlib import Path
import paramiko
import requests

REPO='Qwen/Qwen2.5-VL-7B-Instruct'
REV='cc594898137f460bfe9f0759e9844b3ce807cfb5'
LOCAL=Path('D:/MASQuant复现/models-staging/Qwen2.5-VL-7B-Instruct-'+REV[:12])
REMOTE='/homeB/wujiaheng/models/Qwen2.5-VL-7B-Instruct-'+REV[:12]
GATE='/homeB/wujiaheng/masquant-replication128-20261201/rotate-calA4-bound7'
META=Path(__file__).with_name('official-metadata.json')

def digest(p,git=False):
 h=hashlib.sha1() if git else hashlib.sha256()
 if git:h.update(('blob '+str(p.stat().st_size)+'\0').encode())
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def valid(p,m):
 return p.exists() and p.stat().st_size==m['size'] and digest(p,not bool(m.get('lfs')))==(m['lfs']['sha256'] if m.get('lfs') else m['blobId'])

def download(m):
 target=LOCAL/m['rfilename'];partial=target.with_name(target.name+'.partial')
 if valid(target,m):return
 if target.exists():raise RuntimeError('Existing final file differs; preserve and inspect '+str(target))
 for attempt in range(12):
  try:
   offset=partial.stat().st_size if partial.exists() else 0
   if offset<m['size']:
    headers={'Range':f'bytes={offset}-'} if offset else {}
    url=f'https://huggingface.co/{REPO}/resolve/{REV}/{m["rfilename"]}?download=true&nonce={time.time_ns()}'
    with requests.get(url,headers=headers,stream=True,timeout=(30,120)) as r:
     r.raise_for_status()
     if offset and r.status_code!=206:raise RuntimeError('Server ignored resume Range; preserving partial')
     if offset and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise RuntimeError('Wrong range')
     with partial.open('ab' if offset else 'wb') as f:
      for b in r.iter_content(8<<20):
       if b:f.write(b)
   if not valid(partial,m):raise RuntimeError('Downloaded content hash/size differs '+str(partial))
   partial.rename(target);print('DOWNLOADED VERIFIED',target.name,flush=True);return
  except Exception as e:
   print('DOWNLOAD RETRY',attempt,type(e).__name__,str(e)[:180],flush=True)
   if attempt==11:raise
   time.sleep(10)

def ssh_open(password):
 c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy())
 c.connect('SERVER_ADDRESS',username='wujiaheng',password=password,timeout=20)
 c.get_transport().set_keepalive(30);return c

def command(c,s):
 _,out,err=c.exec_command(s);a=out.read().decode();b=err.read().decode()
 if out.channel.recv_exit_status():raise RuntimeError(b)
 return a

def read_json(sftp,p):
 with sftp.open(p) as f:return json.load(f)

def gate(sftp):
 try:
  summary=read_json(sftp,GATE+'/summary.json')
  with sftp.open(GATE+'/per_question_scores.jsonl') as f:rows=[json.loads(x) for x in f if x.strip()]
 except OSError:return None
 positives={str(x['question_id']) for x in rows if float(x['score'])>0}
 if len(rows)!=128 or len({str(x['question_id']) for x in rows})!=128:return None
 if len(positives)<2:raise RuntimeError('Completed independent set has fewer than two positive questions; no download authorized')
 return dict(summary=summary,count=len(rows),positive_questions=len(positives))

def local_structure():
 index=json.loads((LOCAL/'model.safetensors.index.json').read_text())['weight_map'];observed={}
 for shard in sorted(set(index.values())):
  with (LOCAL/shard).open('rb') as f:
   n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
  for name,entry in header.items():
   if name=='__metadata__':continue
   assert name not in observed;observed[name]=shard
   assert 0<=entry['data_offsets'][0]<=entry['data_offsets'][1]<=(LOCAL/shard).stat().st_size-8-n
 assert observed==index
 config=json.loads((LOCAL/'config.json').read_text())
 assert config['model_type']=='qwen2_5_vl'
 return dict(tensors=len(index),shards=len(set(index.values())),architecture=config['architectures'])

def main():
 password=getpass.getpass('SSH password (not saved): ')
 c=ssh_open(password);sftp=c.open_sftp()
 print('Waiting for independently scored 128 questions and >=2 positive question IDs',flush=True)
 while True:
  g=gate(sftp)
  if g:break
  time.sleep(45)
 print('GATE PASSED',g,flush=True)
 metadata=json.loads(META.read_text());assert metadata['sha']==REV
 files=[x for x in metadata['siblings'] if x['rfilename']!='.gitattributes']
 total=sum(x['size'] for x in files)
 LOCAL.mkdir(parents=True,exist_ok=True)
 assert shutil.disk_usage(LOCAL).free>total+2*(1<<30),'Insufficient local free space'
 remote_free=int(command(c,"df -B1 --output=avail /homeB/wujiaheng | tail -1").strip())
 assert remote_free>total+2*(1<<30),'Insufficient remote free space'
 (LOCAL/'trigger-evidence.json').write_text(json.dumps(g,indent=2));shutil.copy2(META,LOCAL/'official-metadata.json')
 for m in files:download(m)
 structure=local_structure()
 manifest=dict(repo=REPO,revision=REV,structure=structure,files={m['rfilename']:dict(size=m['size'],sha256=digest(LOCAL/m['rfilename'])) for m in files})
 (LOCAL/'verified-manifest.json').write_text(json.dumps(manifest,indent=2))
 command(c,'mkdir -p '+REMOTE)
 for name in [m['rfilename'] for m in files]+['official-metadata.json','trigger-evidence.json','verified-manifest.json']:
  p=LOCAL/name;target=REMOTE+'/'+name;part=target+'.partial';expected=digest(p)
  try:
   if sftp.stat(target).st_size==p.stat().st_size:
    actual=command(c,'sha256sum '+target).split()[0]
    if actual==expected:continue
   raise RuntimeError('Remote final file differs, preserving '+target)
  except FileNotFoundError:pass
  for attempt in range(8):
   try:
    try:offset=sftp.stat(part).st_size
    except FileNotFoundError:offset=0
    assert offset<=p.stat().st_size
    with p.open('rb') as f,sftp.open(part,'ab' if offset else 'wb') as out:
     out.set_pipelined(True);f.seek(offset)
     for b in iter(lambda:f.read(4<<20),b''):out.write(b)
    actual=command(c,'sha256sum '+part).split()[0];assert actual==expected,(name,'remote hash mismatch')
    sftp.rename(part,target);print('REMOTE VERIFIED',name,expected,flush=True);break
   except Exception:
    if attempt==7:raise
    c.close();time.sleep(5);c=ssh_open(password);sftp=c.open_sftp()
 manifest['remote_path']=REMOTE;manifest['remote_verified']=True
 with sftp.open(REMOTE+'/READY.json','w') as f:f.write(json.dumps(manifest,indent=2))
 print('ALL VERIFIED READY',REMOTE,flush=True);c.close()

if __name__=='__main__':main()
