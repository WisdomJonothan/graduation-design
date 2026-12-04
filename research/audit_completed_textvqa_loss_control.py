"""Verify the completed 5000-question task while the separate OCR task runs."""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

BASE = Path('/homeB/wujiaheng')
CONTROL = BASE / 'masquant-author-loss-modal-low-full-20261204'
CANDIDATE = BASE / 'masquant-normalized-modal-low-full-20261204'


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = read(CONTROL / 'registered.json')
    candidate_result = read(CANDIDATE / 'full-results.json')
    candidate = lines(CANDIDATE / 'textvqa-all-scores.jsonl')
    assert candidate_result['verified'] and candidate_result['rank_ratio'] == spec['rank_ratio'] == .05
    assert candidate_result['cmc_bf16_bytes'] == spec['expected_cmc_bf16_bytes'] == 262545408
    rows, tensors, sources = {}, {}, {}
    for name, part in spec['parts'].items():
        if part['dataset'] != 'textvqa':
            continue
        work = CONTROL / 'attempts' / (name + '.try001') / 'results'
        done = read(work / 'done.json')
        assert done['verified'] and not lines(work / 'failures.jsonl')
        assert done['full_registration_sha256'] == sha(CONTROL / 'registered.json')
        assert done['smoothing_sha256'] == spec['smoothing_sha256'] and done['cmc_sha256'] == spec['cmc_sha256']
        assert done['rank_ratio'] == .05 and done['cmc_bf16_bytes'] == 262545408 and not done['zero_weight_mask']
        for key, file in [('input_tensor_trace_sha256', 'input_tensor_trace.jsonl'), ('per_question_scores_sha256', 'per_question_scores.jsonl')]:
            assert done[key] == sha(work / file)
        samples = read(work / 'samples.json')['textvqa_val']
        predictions, traces, scores = [lines(work / f) for f in ['predictions.jsonl', 'input_tensor_trace.jsonl', 'per_question_scores.jsonl']]
        ids = part['original_doc_ids']
        assert len(samples) == len(predictions) == len(traces) == len(scores) == len(ids)
        for values in [samples, predictions, traces]:
            assert [int(r['doc_id']) for r in values] == list(range(len(ids)))
        for i, original in enumerate(ids):
            sample, pred, trace, score = samples[i], predictions[i], traces[i], scores[i]
            assert original not in rows and trace['original_doc_id'] == original and pred['failure'] is None
            value = float(sample['exact_match'])
            assert math.isfinite(value) and 0 <= value <= 1 and value == score['score']
            assert trace['question_id'] == sample['doc']['question_id']
            rows[original] = {'original_doc_id': original, 'score': value, 'prediction': pred['prediction'],
                              'question_id': sample['doc']['question_id'], 'image_id': sample['doc']['flickr_original_url']}
            tensors[original] = trace['inputs']
        metric = read(work / 'summary.json')['results']['textvqa_val']['exact_match,none']
        assert math.isclose(metric, math.fsum(rows[i]['score'] for i in ids) / len(ids), abs_tol=1e-10)
        sources[name] = {'path': str(work), 'done_sha256': sha(work / 'done.json'), 'questions': len(ids)}
    assert set(rows) == set(range(5000)) and [r['original_doc_id'] for r in candidate] == list(range(5000))
    target_tensors = {}
    for name, part in candidate_result['sources'].items():
        if name.startswith('textvqa'):
            for row in lines(Path(part['path']) / 'input_tensor_trace.jsonl'):
                assert row['original_doc_id'] not in target_tensors
                target_tensors[row['original_doc_id']] = row['inputs']
    assert tensors == target_tensors
    assert [(rows[i]['question_id'], rows[i]['image_id']) for i in range(5000)] == [(r['question_id'], r['image_id']) for r in candidate]
    pilot = Path(spec['calibration_stage']) / 'pilot-r005'
    plan = read(pilot / 'evaluation-plan.json')
    pp, ps, pt = [lines(pilot / f) for f in ['predictions.jsonl', 'per_question_scores.jsonl', 'input_tensor_trace.jsonl']]
    assert len(pp) == len(ps) == len(pt) == len(plan['original_doc_ids']) == 128
    for j, i in enumerate(plan['original_doc_ids']):
        assert rows[i]['question_id'] == plan['question_ids'][j] and rows[i]['image_id'] == plan['image_ids'][j]
        assert rows[i]['prediction'] == pp[j]['prediction'] and rows[i]['score'] == ps[j]['score'] and tensors[i] == pt[j]['inputs']
    sys.path.insert(0, str(CANDIDATE))
    from audit_low_budget_full import paired
    results = paired(np.array([r['score'] for r in candidate]), np.array([rows[i]['score'] for i in range(5000)]), [r['image_id'] for r in candidate])
    report = {'verified': True, 'scope': 'Complete TextVQA5000 only. Separate OCRBench still pending; no combined full-experiment completion claimed. Same registered low-CMC loss ablation and planned image-cluster comparison.',
              'questions': 5000, 'author_low_textvqa_percent': math.fsum(rows[i]['score'] for i in range(5000)) / 50,
              'normalized_low_textvqa_percent': candidate_result['official_score_percent']['textvqa'],
              'normalized_minus_author': results, 'four_input_tensors_match': 5000,
              'original_pilot_predictions_scores_inputs_reproduced': 128, 'rank_ratio': .05, 'cmc_bf16_bytes_each': 262545408,
              'sources': sources, 'registration_sha256': sha(CONTROL / 'registered.json')}
    (CONTROL / 'textvqa-complete-while-ocr-pending.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
