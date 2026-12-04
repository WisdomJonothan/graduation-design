"""Bind fixed old permutations to the new checkpoint, without estimating new orders."""
from pathlib import Path
import json
import sys


def main():
 import torch
 import pyarrow.parquet as pq
 sys.path.append('/homeB/wujiaheng/masquant-normalized-modal64-a4-20261204')
 from factorial_common import verify_training,read,digest,save,MAP,MAP_SHA
 parent=Path('/homeB/wujiaheng');project=Path('/homeC/wujiaheng/masquant-repro');cal=parent/'masquant-normalized-modal64-a4-20261204';work=parent/'masquant-normalized-modal-full-20261204';work.mkdir(exist_ok=True);(work/'tmp').mkdir(exist_ok=True)
 profile,reg,done=verify_training(cal,project);bank=read(cal/'factorial-cmc-done.json');pilot=read(cal/'pilot-r02/factorial-eval-done.json')
 assert pilot['verified'] and pilot['official_score_percent']>=66.375 and pilot['smoothing_sha256']==done['checkpoint_sha256']
 assert digest(MAP)==MAP_SHA and digest(Path(bank['cmc']))==bank['cmc_sha256']
 mapping=torch.load(MAP,map_location='cpu',weights_only=True);origin=mapping['metadata'];old_entries=mapping['mappings']
 mapping['metadata']={'scale_sha256':done['checkpoint_sha256'],'cmc':bank['cmc'],'rebound_without_refitting':True,
                      'ordering_origin_file_sha256':MAP_SHA,'ordering_origin_metadata':origin,
                      'meaning':'scale_sha256 binds the runtime checkpoint; channel-order estimates remain those frozen before calibration'}
 target=work/'fixed-order-bound.pt';torch.save(mapping,target)
 check=torch.load(target,map_location='cpu',weights_only=True)
 assert set(check['mappings'])==set(old_entries) and all(torch.equal(v,check['mappings'][name][key]) if torch.is_tensor(v) else v==check['mappings'][name][key] for name,entry in old_entries.items() for key,v in entry.items())
 model=project/'models/Qwen2.5-VL-3B-Instruct';config=read(model/'config.json');cache=project/'author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache'
 fit={'scale_sha256':done['checkpoint_sha256'],'mapping_sha256':digest(target),'trace_config':{'model':str(model),'model_config':config,'cache':str(cache)},
      'scale_budget':13104,'methods':{},'scope':'Fixed group64-modal; no width fitting and no reordering; source order unchanged from before A4 calibration'}
 (work/'fit').mkdir(exist_ok=True);save(work/'fit/widths.json',fit)
 giant=read(parent/'masquant-splitq-all4-full-20261203/registered.json')['parts']['textvqa-long']['original_doc_ids']
 table=pq.read_table(sorted((project/'data/textvqa-val').glob('val*.parquet')),columns=['question_id','flickr_original_url'])
 assert len(table)==5000
 parts={}
 for i in range(10):parts[f'textvqa-{i}']={'dataset':'textvqa','original_doc_ids':[n for n in range(5000) if n%10==i and n not in giant],'cap_mib':20000}
 parts['textvqa-long']={'dataset':'textvqa','original_doc_ids':giant,'cap_mib':22500};parts['ocrbench']={'dataset':'ocrbench','original_doc_ids':list(range(1000)),'cap_mib':20000}
 assert sorted(n for p in parts.values() if p['dataset']=='textvqa' for n in p['original_doc_ids'])==list(range(5000))
 (work/'plans').mkdir(exist_ok=True)
 for name,part in parts.items():
  ids=part['original_doc_ids']
  if part['dataset']=='textvqa':
   plan={'original_doc_ids':ids,'question_ids':[table['question_id'][n].as_py() for n in ids],'image_ids':[table['flickr_original_url'][n].as_py() for n in ids],
         'scope':'Complete full-task partition; large cases separated only for memory, no rescaling or omission'}
   save(work/'plans'/(name+'.json'),plan);part['plan']=str(work/'plans'/(name+'.json'))
 spec={'scope':'Full TextVQA5000 and OCRBench1000 validation of the preregistered eligible normalized-modal A4 high-rank candidate',
       'calibration_stage':str(cal),'profile':profile,'rank_ratio':.2,'scales':done['checkpoint'],'smoothing_sha256':done['checkpoint_sha256'],
       'cmc':bank['cmc'],'cmc_sha256':bank['cmc_sha256'],'mapping':str(target),'mapping_sha256':digest(target),'ordering_origin_sha256':MAP_SHA,
       'permutation_tensors_unchanged':True,'pilot_score_percent':pilot['official_score_percent'],'parts':parts,'zero_weight_mask':False,
       'evaluation_script':'Pinned author eval_budget harness; no change to bit width, loss parameters, prompt, image processing, EOS or scoring between pilot and full task'}
 save(work/'registered.json',spec);print(work/'registered.json',flush=True)


if __name__=='__main__':main()
