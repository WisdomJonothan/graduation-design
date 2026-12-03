import json
import statistics
from collections import defaultdict
from pathlib import Path

root=Path('results')
def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def collect(bias):
    out={}
    for part in (0,1):
        stem=f'author-ocr-a6-eos-{bias}-part{part}-20261130'
        logs=root/f'{stem}-full'
        scored=root/f'{stem}-500'
        manifest=json.loads((scored/'partition_manifest.json').read_text())
        assert manifest['original_doc_ids']==list(range(part*500,(part+1)*500))
        samples=json.loads((scored/'samples.json').read_text())['ocrbench']
        predictions=read_lines(logs/'predictions.jsonl')
        traces=read_lines(logs/'token_trace.jsonl')
        assert len(samples)==len(predictions)==500
        trace_map={row['doc_id']:row for row in traces}
        assert len(trace_map)==len(traces)
        official=json.loads((scored/'summary.json').read_text())['results']['ocrbench']['ocrbench_accuracy,none']
        # Author aggregation always divides by1000, including for500-question partitions.
        assert abs(sum(row['ocrbench_accuracy']['score'] for row in samples)/1000-official)<1e-9
        for local,(sample,pred) in enumerate(zip(samples,predictions)):
            assert sample['doc_id']==pred['doc_id']==local
            trace=trace_map.get(local)
            if pred['failure'] is None:
                assert trace is not None
            if trace is not None:
                assert trace['original_doc_id']==part*500+local
                assert trace['eos_bias']==bias and trace['eos_id']==151645 and trace['use_cache']
            out[part*500+local]={'sample':sample,'pred':pred,'trace':trace}
    assert set(out)==set(range(1000))
    return out

a,b=collect(0),collect(2)
summary={}
for name,run in [('original',a),('eos_plus2',b)]:
    scores=[v['sample']['ocrbench_accuracy']['score'] for v in run.values()]
    traces=[v['trace'] for v in run.values() if v['trace'] is not None]
    summary[name]={'score':statistics.mean(scores)*100,'correct':sum(scores),
        'failures':sum(v['pred']['failure'] is not None for v in run.values()),
        'eos':sum(v['output_ids'][-1]==151645 for v in traces),
        'at_cap':sum(len(v['output_ids'])==128 for v in traces),
        'mean_length':statistics.mean(len(v['output_ids']) for v in traces)}
rows=[];categories=defaultdict(list)
for doc_id in range(1000):
    x,y=a[doc_id],b[doc_id]
    assert x['sample']['doc']==y['sample']['doc']
    metric0,metric2=x['sample']['ocrbench_accuracy'],y['sample']['ocrbench_accuracy']
    assert metric0['ground_truth']==metric2['ground_truth']
    check=None
    if x['trace'] is not None and y['trace'] is not None:
        tx,ty=x['trace'],y['trace']
        assert tx['input_ids']==ty['input_ids']
        s0,s2=tx['output_ids'],ty['output_ids']
        check=s0[0]==s2[0] and s2[:-1]==s0[:len(s2)-1] and (s2[-1]==151645 or s2==s0)
    delta=metric2['score']-metric0['score']
    categories[metric0['question_type']].append((metric0['score'],metric2['score']))
    rows.append({'doc_id':doc_id,'question_type':metric0['question_type'],
        'question':x['sample']['doc'].get('question'),'answers':metric0['ground_truth'],
        'original':x['pred']['prediction'],'biased':y['pred']['prediction'],
        'score_original':metric0['score'],'score_biased':metric2['score'],
        'delta':delta,'prefix_consistent':check,
        'failure_original':x['pred']['failure'],'failure_biased':y['pred']['failure']})
summary['paired']={'gain':statistics.mean(v['delta'] for v in rows)*100,
    'improved':sum(v['delta']>0 for v in rows),'worsened':sum(v['delta']<0 for v in rows),
    'prefix_inconsistent':sum(v['prefix_consistent'] is False for v in rows)}
by_category={name:{'n':len(values),'original_correct':sum(a for a,b in values),
    'biased_correct':sum(b for a,b in values)} for name,values in categories.items()}
report={'summary':summary,'categories':by_category,'scope':'Full OCRBench1000, matched W4A6. Two500 partitions per condition. EOS +2 after first token, max_new_tokens128. Original author scoring.','rows':rows}
(root/'ocr-a6-eos-audit-20261130.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(summary,indent=2))
print(json.dumps(by_category,indent=2))

import hashlib
import tarfile
archive_path=Path('ocr-a6-eos-results-20261130.tar.gz')
with tarfile.open(archive_path,'w:gz') as archive:
    for bias in (0,2):
        for part in (0,1):
            stem=f'author-ocr-a6-eos-{bias}-part{part}-20261130'
            archive.add(root/f'{stem}-full')
            archive.add(root/f'{stem}-500')
            archive.add(root/f'ocr-a6-eos-{bias}-part{part}-20261130.log')
    for name in ['build_ocr_eos.py','ocr_eos_shard_eval.py','run_ocr_eos.py',
                 'run_ocr_eos.sh','run_ocr_eos_all.sh','audit_ocr_eos.py']:
        archive.add(name)
    archive.add(root/'ocr-a6-eos-audit-20261130.json')
(root/'ocr-a6-eos-completed-20261130.json').write_text(json.dumps({
    'archive':str(archive_path),'sha256':hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    'scope':'All four OCRBench500 partitions completed and joined to1000 paired examples'},indent=2))
