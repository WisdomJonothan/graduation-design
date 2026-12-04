"""Derive a rank-aware harness without modifying any running high-rank job."""
from pathlib import Path
import hashlib
import json


def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def main():
    work=Path(__file__).resolve().parent
    source=work/'sources';records={}
    text=(source/'eval_normalized_full.py').read_text()
    text=replace_once(text,"spec=read(work/'registered.json');part=spec['parts'][a.part];profile,reg,done=verify_training(Path(spec['calibration_stage']),project)","spec=read(work/'registered.json');part=spec['parts'][a.part];profile,reg,done=verify_training(Path(spec['calibration_stage']),project)\n rank=spec['rank_ratio'];require(rank in (.05,.2),'Unsupported rank');factor_bytes={.05:262545408,.2:1027104768}[rank]")
    text=replace_once(text,"record['rank_ratio']==.2 and record['scales_per_token']==13104 and record['cmc_bf16_bytes']==1027104768","record['rank_ratio']==rank and record['scales_per_token']==13104 and record['cmc_bf16_bytes']==factor_bytes")
    text=replace_once(text,"'--method','group64-modal','--rank','.2'","'--method','group64-modal','--rank',str(rank)")
    (work/'eval_normalized_full.py').write_text(text);records['eval_normalized_full.py']=hashlib.sha256(text.encode()).hexdigest()
    text=(source/'aggregate_normalized_full.py').read_text()
    text=replace_once(text,"spec=read(work/'registered.json'); texts={}; ocr={}; sources={}; traces={}","spec=read(work/'registered.json'); texts={}; ocr={}; sources={}; traces={}\n    rank=spec['rank_ratio'];assert rank in (.05,.2);factor_bytes={.05:262545408,.2:1027104768}[rank]")
    text=replace_once(text,"done['rank_ratio']==.2 and done['cmc_bf16_bytes']==1027104768","done['rank_ratio']==rank and done['cmc_bf16_bytes']==factor_bytes")
    text=replace_once(text,"pilot=Path(spec['calibration_stage'])/'pilot-r02'","pilot=Path(spec['calibration_stage'])/('pilot-r02' if rank==.2 else 'pilot-r005')")
    text=replace_once(text,"'rank_ratio':.2,'cmc_bf16_bytes':1027104768","'rank_ratio':rank,'cmc_bf16_bytes':factor_bytes")
    (work/'aggregate_normalized_full.py').write_text(text);records['aggregate_normalized_full.py']=hashlib.sha256(text.encode()).hexdigest()
    text=(source/'queue_normalized_full.py').read_text()
    text=replace_once(text,"   for gpu in (0,1,2,3):","   prior=json.loads((WORK.parent/'masquant-author-loss-modal-full-20261204/status.json').read_text())\n   dispatched=set(prior.get('active',{}))|set(prior.get('complete',{}))|set(prior.get('failed',[]))\n   if len(dispatched)<12:\n    save('status.json',{'phase':'waiting for all author-loss full jobs to dispatch','active':{},'complete':complete,'failed':failed,'time':time.strftime('%F %T')});time.sleep(5);continue\n   for gpu in (0,1,2,3):")
    (work/'queue_normalized_full.py').write_text(text);records['queue_normalized_full.py']=hashlib.sha256(text.encode()).hexdigest()
    records['sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')}
    (work/'harness-derivation.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
