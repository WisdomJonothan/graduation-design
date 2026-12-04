"""Compute only the comparisons registered before Dec4 QA outcomes."""
import argparse
import json
from pathlib import Path
import sys


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s]


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);a=ap.parse_args();work=a.work.resolve();parent=work.parent
 import numpy as np
 registered=read(work/'analysis-registered.json');baseline=read(work/'frozen-baselines.json');data={k:np.asarray(v['scores'],dtype=np.float64) for k,v in baseline.items()}
 aliases={}
 for prefix,stage in [('modal_author','masquant-train-modal64-20261204'),('normalized_contiguous','masquant-normalized-contig64-a4-20261204'),('normalized_modal','masquant-normalized-modal64-a4-20261204')]:
  for label in ('r02','r005'):aliases[prefix+'_'+label]=parent/stage/('pilot-'+label)
 aliases['normalized_a8_r02']=parent/'masquant-normalized-global-a8-20261204/pilot-r02'
 missing=[name for name,p in aliases.items() if not (p/'factorial-eval-done.json').exists()]
 if missing:
  print(json.dumps({'status':'waiting for verified128 endpoints','missing':missing}));sys.exit(2)
 traces=[];endpoints={}
 for name,p in aliases.items():
  done=read(p/'factorial-eval-done.json');scores=rows(p/'per_question_scores.jsonl');trace=rows(p/'token_trace.jsonl');plan=read(p/'evaluation-plan.json')
  assert done['verified'] and done['failures']==0 and done['questions']==128
  assert [s['question_id'] for s in scores]==plan['question_ids']==baseline['author_contiguous_r02']['question_ids']
  assert plan['image_ids']==baseline['author_contiguous_r02']['image_ids'] and len(set(plan['image_ids']))==128
  assert done['input_tensor_trace_sha256']=='39e19200114e43bc24fec3d1cc742b48c1a357dca75ab330e63d036eb1cc01e3'
  actual=rows(p/'input_tensor_trace.jsonl');traces.append(actual)
  data[name]=np.asarray([s['score'] for s in scores],dtype=np.float64)
  assert abs(data[name].mean()*100-done['official_score_percent'])<1e-8
  endpoints[name]={'score_percent':data[name].mean()*100,'cmc_bf16_bytes':done['cmc_bf16_bytes'],
                   'profile':done['profile'],'input_tensor_sha256':done['input_tensor_trace_sha256'],
                   'generation':{'mean_tokens':float(np.mean([len(t['output_ids']) for t in trace])),
                                 'length_cap_fraction':float(np.mean([len(t['output_ids'])==128 for t in trace]))}}
 assert all(t==traces[0] for t in traces)
 indices=np.random.default_rng(20261204).integers(0,128,size=(20000,128));family=len(registered['contrasts']);assert family==17
 contrasts={}
 for item in registered['contrasts']:
  delta=sum(weight*data[name] for name,weight in item['weights'].items());boot=delta[indices].mean(axis=1)*100;tail=.05/(2*family)
  contrasts[item['name']]={'gain_pp':float(delta.mean()*100),'image_bootstrap95_pp':np.quantile(boot,[.025,.975]).tolist(),
                          'family17_bonferroni_pp':np.quantile(boot,[tail,1-tail]).tolist(),
                          'positive_zero_negative_images':[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())]}
 result={'scope':registered['scope'],'registered_at':registered['registered_at'],'endpoints':endpoints,
         'baseline_scores_percent':{k:float(data[k].mean()*100) for k in baseline},'contrasts':contrasts,
         'bootstrap':registered['bootstrap'],'input_tensors_all_new_arms_identical':128,
         'interpretation':'Fixed exploratory development cohort, not a new independent evaluation. Report both point estimates and intervals; do not treat local training loss as QA accuracy.'}
 (work/'factorial-paired.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 text=['四组校准/七组固定128题评测：配对结果','']
 for n,v in endpoints.items():text.append(f"{n}: {v['score_percent']:.6f}; CMC {v['cmc_bf16_bytes']} B")
 text += ['','预登记对照：差值（百分点）、95%区间、17项同时校正区间']
 for n,v in contrasts.items():text.append(f"{n}: {v['gain_pp']:+.6f}; {v['image_bootstrap95_pp']}; {v['family17_bonferroni_pp']}")
 (work/'factorial-paired.txt').write_text('\n'.join(text)+'\n',encoding='utf8');print('\n'.join(text))


if __name__=='__main__':main()
