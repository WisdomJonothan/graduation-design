from pathlib import Path
from statistics import mean
import json,time
root=Path(__file__).resolve().parent
for source in (root.parent/'teacher-dec16',root):
    report={}
    for group in ('draw1-seed3','draw2-seed4'):
        report[group]={}
        for arm in ('author','mean','bt25'):
            folder=source/f'probe-{group}-{arm}'
            while not (folder/'diagnostic-summary.json').exists():
                time.sleep(30)
            rows=[json.loads(line) for line in (folder/'diagnostic.jsonl').read_text().splitlines()]
            assert [r['index'] for r in rows]==list(range(128))
            fields=['first_match','avg_match','kl']
            if source==root:
                fields+=['content_match','body_match','end_match']
            metrics={}
            for field in fields:
                samples=[r[field] for r in rows if r[field] is not None]
                metrics[field]=dict(n=len(samples),average=mean(samples) if samples else None)
            report[group][arm]=metrics
    (source/'dec16-comparison.json').write_text(json.dumps(report,indent=2))
