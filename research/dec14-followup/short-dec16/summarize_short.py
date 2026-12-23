from pathlib import Path
import json,time,sys
from statistics import mean
root=Path(__file__).resolve().parent
def metrics(rows):
    report={'n':len(rows)}
    for k in ('first_match','content_match','end_match','avg_match','normalized','drift','ended','tokens'):
        values=[r[k] for r in rows if r.get(k) is not None]
        if values: report[k]=mean(values)
    return report
def summarize():
    data={}
    for stage in ('probe','free'):
        for group in ('draw1-seed3','draw2-seed4'):
            refs=None
            for arm in ('author','mean','bt25'):
                name=f'{stage}-{group}-{arm}'
                folder=root/name
                if not (folder/'diagnostic-summary.json').is_file():continue
                rows=list(map(json.loads,(folder/'diagnostic.jsonl').read_text().splitlines()))
                assert [r['index'] for r in rows]==list(range(128))
                if stage=='free':
                    keys=[r['ref_ids'] for r in rows]
                    assert refs is None or keys==refs
                    refs=keys
                result={'all':metrics(rows)}
                for i,k in enumerate(('subject','color','scene','reading')):
                    result[k]=metrics([r for r in rows if r['prompt_type']==i])
                if stage=='free':
                    result['excluding_none']=metrics([r for r in rows if not r['ref_none']])
                    result['reading_non_none']=metrics([r for r in rows if r['prompt_type']==3 and not r['ref_none']])
                data[name]=result
    return data
for _ in range(1440):
    data=summarize()
    out=root/'short-progress.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(out)
    if len(data)==12 or '--watch' not in sys.argv:break
    time.sleep(30)
