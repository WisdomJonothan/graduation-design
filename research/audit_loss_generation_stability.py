"""Descriptive matched-loss generation diagnostics from existing predictions only."""
from pathlib import Path
import collections
import hashlib
import json
import math

import numpy as np

BASE=Path('/homeB/wujiaheng')
STAGES={'author-high':'masquant-author-loss-modal-full-20261204',
        'mean-high':'masquant-normalized-modal-full-20261204',
        'author-low':'masquant-author-loss-modal-low-full-20261204',
        'mean-low':'masquant-normalized-modal-low-full-20261204'}


def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    output={'scope':'Post hoc descriptive TextVQA5000 output diagnostics. No rerun, altered decoding, independent test, or causal mechanism claim. Token lengths include any terminal EOS; reaching128 without terminal EOS is recorded literally and is not a proof of every possible stopping condition.',
            'definitions':{'long_output':'at least16 generated token IDs','repeat4_fraction':'(number of4-token windows minus unique4-token windows)/number of4-token windows, terminal EOS removed','high_repeat4':'at least16 nonterminal tokens and repeat4_fraction>=0.5','terminal_eos_ids':[151643,151645]},'arms':{},'paired':{}}
    records={}
    for arm,name in STAGES.items():
        stage=BASE/name
        aggregate=stage/'full-results.json'
        if aggregate.exists():
            sources=read(aggregate)['sources'];score_rows=lines(stage/'textvqa-all-scores.jsonl')
        else:
            report=read(stage/'textvqa-complete-while-ocr-pending.json');assert report['verified'];sources=report['sources'];score_rows=None
        values={}
        for part,info in sources.items():
            if not part.startswith('textvqa'):continue
            p=Path(info['path']);ids=read(stage/'registered.json')['parts'][part]['original_doc_ids']
            tokens=lines(p/'token_trace.jsonl');samples=read(p/'samples.json')['textvqa_val'];assert len(ids)==len(tokens)==len(samples)
            for j,(oid,row,sample) in enumerate(zip(ids,tokens,samples)):
                assert row['doc_id']==j and oid not in values
                out=row['output_ids'];assert 0<len(out)<=128
                body=out[:-1] if out[-1] in (151643,151645) else out
                windows=[tuple(body[i:i+4]) for i in range(len(body)-3)]
                repeat=(len(windows)-len(set(windows)))/len(windows) if windows else 0
                values[oid]={'score':float(sample['exact_match']),'length':len(out),'terminal_eos':out[-1] in (151643,151645),
                             'reached128_without_terminal_eos':len(out)==128 and out[-1] not in (151643,151645),
                             'repeat4_fraction':repeat,'high_repeat4':len(body)>=16 and repeat>=.5}
        assert set(values)==set(range(5000))
        if score_rows is not None:assert all(values[r['original_doc_id']]['score']==r['score'] for r in score_rows)
        rows=[values[i] for i in range(5000)];lengths=np.array([r['length'] for r in rows]);records[arm]=rows
        output['arms'][arm]={'questions':5000,'score_percent':100*math.fsum(r['score'] for r in rows)/5000,
                             'mean_generated_token_ids':float(lengths.mean()),'median_generated_token_ids':float(np.median(lengths)),
                             'p95_generated_token_ids':float(np.quantile(lengths,.95)),
                             'long_output_count':int((lengths>=16).sum()),'terminal_eos_count':sum(r['terminal_eos'] for r in rows),
                             'reached128_without_terminal_eos_count':sum(r['reached128_without_terminal_eos'] for r in rows),
                             'high_repeat4_count':sum(r['high_repeat4'] for r in rows),'source_result_sha256':sha(aggregate if aggregate.exists() else stage/'textvqa-complete-while-ocr-pending.json')}
    for rank in ['high','low']:
        a,n=records['author-'+rank],records['mean-'+rank]
        paired={'better_score':sum(y['score']>x['score'] for x,y in zip(a,n)),
                'same_score':sum(y['score']==x['score'] for x,y in zip(a,n)),
                'worse_score':sum(y['score']<x['score'] for x,y in zip(a,n))}
        for key in ['reached128_without_terminal_eos','high_repeat4']:
            paired[key]={'author_only':sum(x[key] and not y[key] for x,y in zip(a,n)),
                          'mean_only':sum(y[key] and not x[key] for x,y in zip(a,n)),
                          'both':sum(x[key] and y[key] for x,y in zip(a,n))}
        output['paired'][rank]=paired
    out=BASE/'masquant-token-weight-audit-20261204/loss-generation-stability.json';out.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output),flush=True)


if __name__=='__main__':main()
