import json
from pathlib import Path

BASE = Path('/homeB/wujiaheng/b0-recovery-1224')
for i in range(3):
    out = BASE / f'onsetg-{i}'
    base_dir = BASE / f'input-{i}/out'
    rows = [json.loads(x) for x in (out / 'per_question_scores.jsonl').read_text().splitlines()]
    base = [json.loads(x) for x in (base_dir / 'per_question_scores.jsonl').read_text().splitlines()]
    assert [r['question_id'] for r in rows] == [r['question_id'] for r in base]
    assert not (out / 'failures.jsonl').read_text().strip()
    res = dict(
        name=f'onsetg-{i}',
        n=len(rows),
        base=round(100 * sum(r['score'] for r in base) / len(base), 4),
        new=round(100 * sum(r['score'] for r in rows) / len(rows), 4),
        better=sum(y['score'] > x['score'] for x, y in zip(base, rows)),
        worse=sum(y['score'] < x['score'] for x, y in zip(base, rows)),
    )
    res['delta'] = round(res['new'] - res['base'], 4)
    (out / 'diagnostic-summary.json').write_text(json.dumps(res, indent=2))
    print(res)
