"""Audit the frozen paired feedback pilot using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    return [json.loads(v) for v in path.read_text(encoding='utf8').splitlines() if v]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, probability):
    values = sorted(values)
    p = (len(values)-1)*probability
    low = int(p)
    return values[low] + (values[min(low+1, len(values)-1)]-values[low])*(p-low)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=Path, required=True)
    a = ap.parse_args()
    arms = {}
    fields = ('smoothing_sha256','mapping_sha256','width_map_sha256','main_weight_sha256',
              'plan_sha256','cmc_mother_sha256','rank_ratio','cmc_bf16_bytes','dtype','eos_bias',
              'max_new_tokens','scales_per_token','input_tensor_trace_sha256')
    for name in ('original', 'feedback'):
        folder = a.stage/name
        done = read(folder/'feedback-eval-done.json')
        scores = rows(folder/'per_question_scores.jsonl')
        samples = read(folder/'samples.json')['textvqa_val']
        tokens = rows(folder/'token_trace.jsonl')
        plan = read(folder/'evaluation-plan.json')
        assert done['verified'] and done['failures'] == 0
        assert len(scores) == len(samples) == len(tokens) == 128
        assert len(set(plan['image_ids'])) == 128
        assert [r['doc_id'] for r in scores] == list(range(128))
        assert [r['question_id'] for r in scores] == plan['question_ids']
        assert [r['original_doc_id'] for r in scores] == plan['original_doc_ids']
        assert all(s['score'] == sample['exact_match'] for s,sample in zip(scores,samples))
        assert abs(statistics.mean(r['score'] for r in scores)*100-done['official_score_percent']) < 1e-9
        assert digest(folder/'per_question_scores.jsonl') == done['per_question_scores_sha256']
        assert digest(folder/'input_tensor_trace.jsonl') == done['input_tensor_trace_sha256']
        assert all(0 < len(t['output_ids']) <= 128 and t['eos_bias'] == 0 for t in tokens)
        arms[name] = {'done': done, 'scores':scores, 'plan':plan, 'tokens':tokens}
    old,new = arms['original'],arms['feedback']
    assert old['plan'] == new['plan']
    assert all(old['done'][f] == new['done'][f] for f in fields)
    assert rows(a.stage/'original/input_tensor_trace.jsonl') == rows(a.stage/'feedback/input_tensor_trace.jsonl')
    delta = [(n['score']-o['score'])*100 for o,n in zip(old['scores'],new['scores'])]
    rng = random.Random(2)
    draws = [statistics.mean(rng.choices(delta,k=128)) for _ in range(20000)]
    result = {'scope':'Exploratory fixed 128-image development pilot; one question per image.',
              'questions':128,'images':128,'scores_percent':{n: v['done']['official_score_percent'] for n,v in arms.items()},
              'feedback_minus_original_pp':statistics.mean(delta),'paired_image_bootstrap_95ci_pp':[quantile(draws,.025),quantile(draws,.975)],
              'wins_ties_losses':[sum(d>0 for d in delta),sum(d==0 for d in delta),sum(d<0 for d in delta)],
              'bootstrap':{'replicates':20000,'seed':2,'unit':'image','single_descriptive_contrast':True},
              'common':{f:old['done'][f] for f in fields},
              'compensation_macs_per_image_token':{n:v['done']['runtime']['correction_macs_per_vision_row'] for n,v in arms.items()},
              'generation':{n:{'mean_tokens':statistics.mean(len(t['output_ids']) for t in v['tokens']),
                                  'length_cap_128':sum(len(t['output_ids'])==128 for t in v['tokens'])} for n,v in arms.items()},
              'checks':'128 question IDs, image IDs, official sample scores, complete generation protocol, identical main weights and all four actual input-tensor traces.',
              'decision':'No observed QA improvement; do not expand this unchanged feedback configuration to full evaluation.',
              'interpretation':'Local clean-feature reconstruction improved in six projections, but this did not translate to improved QA on the fixed development cohort. No claim of a statistically confirmed decrease follows from the point estimate alone.'}
    (a.stage/'feedback-paired.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    text=(f"输出反馈128题配对结果\n原CMC {result['scores_percent']['original']:.6f}；反馈 {result['scores_percent']['feedback']:.6f}\n"
          f"差值 {result['feedback_minus_original_pp']:+.6f} 个百分点；95%区间 {result['paired_image_bootstrap_95ci_pp']}\n"
          f"逐题胜/平/负 {result['wins_ties_losses']}。主权重、128题实际四类输入、位宽、提示和解码一致。\n"
          "局部特征误差下降未转化为本次问答提升；该固定版本不扩大到全量。\n")
    (a.stage/'feedback-paired.txt').write_text(text,encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
