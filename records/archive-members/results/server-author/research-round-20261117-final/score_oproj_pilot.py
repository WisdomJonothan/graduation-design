import json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from lmms_eval.tasks.textvqa.utils import textvqa_process_results
from statistics import mean
root=Path(__file__).resolve().parent
docs=[]
for p in sorted((root/'data/textvqa-val').glob('validation-*.parquet')):
    docs.extend(pq.read_table(p,columns=['question_id','question','answers']).to_pylist())
variants={'a8cal_w4a4':'author-textvqa-w4a4-a8cal-probe-16','bf16':'author-textvqa-bf16-full','original_a4':'author-textvqa-w4a4-full',
          'oproj_a8':'author-textvqa-w4a4-oproj-a8-probe-16',
          'oproj_a16':'author-textvqa-w4a4-oproj-a16-probe-16'}
report={'scope':'Fixed first 16 validation questions, exploratory pilot; not overall accuracy',
        'ids':list(range(16)),'scoring':'lmms_eval 0.4.0 textvqa_process_results',
        'attention_note':'Quantized decoder uses SDPA despite config flash_attention_2; BF16 reference uses original FA2.',
        'baseline_provenance_note':'Historical predictions reused from same local dataset and evaluation pipeline; historical per-image hashes unavailable.',
        'variants':{}}
for v,folder in variants.items():
    p=root/'results'/folder/'predictions.jsonl'
    if not p.exists():continue
    allrows=[json.loads(s) for s in p.read_text().splitlines()]
    if len(allrows)<16:continue
    rows={r['doc_id']:r for r in allrows}
    assert all(i in rows for i in range(16))
    details=[]
    for i in range(16):
        row=rows[i];doc=docs[i];pred=row['prediction']
        score=textvqa_process_results(doc,[pred])['exact_match']
        details.append(dict(doc_id=i,question_id=doc['question_id'],question=doc['question'],prediction=pred,
             score=score,failure=row['failure'],characters=len(pred),replacement_characters=pred.count('\ufffd')))
    report['variants'][v]={'percent':100*mean(r['score'] for r in details),
        'positive_questions':sum(r['score']>0 for r in details),'failures':sum(bool(r['failure']) for r in details),'details':details}
(root/'results/w4a4-causal-probes/pilot_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for v,r in report['variants'].items(): print(v,r['percent'],r['positive_questions'],r['failures'])
