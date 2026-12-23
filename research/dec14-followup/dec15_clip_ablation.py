import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent
groups = ('attention', 'mlp')
draws = ('draw1','draw2')
required = {(draw, group):root/f'clip3-{group}-{draw}'/'out-v1' for draw in draws for group in groups}
while not all((path/'paired.json').exists() for path in required.values()):
    time.sleep(60)

def load(path):
    rows = list(map(json.loads,(path/'per_question_scores.jsonl').read_text().splitlines()))
    assert len(rows)==128
    return {r['question_id']:r['score'] for r in rows}

report = {}
for draw in draws:
    full = root/f'clip6-fresh-{draw}'/'out-v1'
    pair = json.loads((full/'paired.json').read_text())
    scores = {group:load(required[draw,group]) for group in groups}
    scores['both'] = load(full)
    assert all(row.keys()==scores['both'].keys() for row in scores.values())
    points = {k:100*sum(v.values())/128 for k,v in scores.items()}
    report[draw] = dict(baseline=pair['baseline'], scores=points,
                        deltas={k:v-pair['baseline'] for k,v in points.items()},
                        interaction=points['both']-points['attention']-points['mlp']+pair['baseline'])
path = root/'dec15-clip-projection-ablation.json'
temporary = path.with_suffix('.partial')
temporary.write_text(json.dumps(report,indent=2)+'\n')
temporary.replace(path)

