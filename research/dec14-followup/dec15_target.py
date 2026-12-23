import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent
def save(name, data):
    target = root / name
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(target)

def evaluate_baseline():
    report = json.loads((root/'experiment-2-six-pair-progress.json').read_text())
    if report['pending_arms']:
        return False
    pairs = list(report['pairs'].values())
    assert len(pairs)==6 and all(p['question_inputs_different_from_first_pair']==0 for p in pairs)
    average = sum(p['scores']['author'] for p in pairs)/6
    results = {}
    for name in ('mean','bt25'):
        gains = [round(p['scores'][name]-p['scores']['author'],6) for p in pairs]
        gain = sum(gains)/6
        wins = sum(d>0 for d in gains)
        results[name] = dict(gain=gain,wins=wins,passed=round(gain,8)>=2 and wins>=5)
    save('dec15-target-results.json',dict(author_average=average, target=average+2, results=results))
    return True

def evaluate_phases():
    data = {}
    for pair in ('draw1-seed3','draw2-seed4'):
        path = root / ('phase128-'+pair)
        if not (path/'out-v1/done.json').exists():
            return False
        plan = json.loads((path/'plan.json').read_text())
        if data:
            assert plan == first_plan
        first_plan = plan
        result = json.loads((path/'out-v1/phase-comparison.json').read_text())
        assert result['same_version_tokens_reproduced'] and result['questions']==128
        data[pair] = result
    save('dec15-phase128-results.json',data)
    return True

baseline = phases = False
while not (baseline and phases):
    baseline = baseline or evaluate_baseline()
    phases = phases or evaluate_phases()
    if not (baseline and phases):
        time.sleep(60)

