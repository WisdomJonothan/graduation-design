import json
from pathlib import Path
from statistics import mean, median

work = Path(__file__).resolve().parent
plan = json.loads((work / 'plan.json').read_text())

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

data = {}
inputs = None
for arm in ('author', 'mean', 'bt25'):
    path = work / f'v2-{arm}'
    marker = json.loads((path / 'verified.json').read_text())
    diagnostic = read_rows(path / 'stop-diagnostic.jsonl')
    traces = read_rows(path / 'input_tensor_trace.jsonl')
    assert marker['questions'] == len(diagnostic) == len(traces) == 24
    assert {r['question_id'] for r in diagnostic} == set(plan['question_ids'])
    by_question = {r['question_id']: r['inputs'] for r in traces}
    if inputs is None:
        inputs = by_question
    assert by_question == inputs
    diagnostic = {r['question_id']: r for r in diagnostic}
    data[arm] = (marker['official_score_percent'], diagnostic)

result = {}
for group in ('all', 'one_word', 'two_or_three_words'):
    ids = [item['question_id'] for item in plan['items'] if group == 'all'
           or item['stratum'] == group]
    assert len(ids) == (24 if group == 'all' else 12)
    result[group] = {'questions': len(ids), 'arms': {}}
    for arm, (accuracy, diagnostic) in data.items():
        rows = [diagnostic[qid] for qid in ids]
        result[group]['arms'][arm] = {
            'first_reference_token_top1': sum(r['first_reference_token_is_top1'] for r in rows),
            'median_first_reference_token_prob': median(r['reference_token_probs'][0] for r in rows),
            'median_max_premature_stop_prob': median(max(r['premature_stop_probs']) for r in rows),
            'mean_stop_prob_at_reference_end': mean(r['eos_prob_after_answer'] for r in rows),
            'stop_token_top1_at_reference_end': sum(r['eos_margin_after_answer'] > 0 for r in rows),
        }
        if group == 'all':
            result[group]['arms'][arm]['textvqa'] = accuracy
target = work / 'summary-v2.json'
temporary = target.with_suffix('.partial')
temporary.write_text(json.dumps(result, indent=2) + '\n')
temporary.replace(target)

