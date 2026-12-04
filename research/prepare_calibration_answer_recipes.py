"""Prepare small, length-matched calibration-only token recipes; no GPU training."""
from pathlib import Path
import hashlib
import json
import random

from transformers import AutoTokenizer

BASE = Path('/homeB/wujiaheng')
PROJECT = Path('/homeC/wujiaheng/masquant-repro')
AUDIT = BASE / 'masquant-token-weight-audit-20261204'
OUT = BASE / 'masquant-answer-prefix-recipes-20261204'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((AUDIT / 'prompt-only-source-audit.json').read_text())
    assert audit['verified'] and audit['samples'] == 128
    dataset_path = PROJECT / 'author/masquant/dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json'
    assert sha(dataset_path) == audit['source_sha256'][str(dataset_path)]
    dataset = json.loads(dataset_path.read_text())[:128]
    model = PROJECT / 'models/Qwen2.5-VL-3B-Instruct'
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    answers = [[c['value'] for c in row['conversations'] if c['from'] == 'gpt'][-1] for row in dataset]
    tokens = [tokenizer.encode(answer, add_special_tokens=False) for answer in answers]
    length = min(32, min(map(len, tokens)))
    assert length > 0
    # All arms get exactly the same number of extra text tokens. A full
    # derangement also prevents a shuffled answer from retaining its image.
    rng = random.Random(20261204)
    order = list(range(128))
    for _ in range(10000):
        rng.shuffle(order)
        if all(i != j and dataset[i]['image'] != dataset[j]['image']
               and tokens[i][:length] != tokens[j][:length] for i, j in enumerate(order)):
            break
    else:
        raise RuntimeError('Could not construct a distinct length-matched shuffle')
    assert sorted(order) == list(range(128))
    records = []
    for i, j in enumerate(order):
        assert dataset[i]['image'] == audit['records'][i]['image']
        records.append({'index': i, 'image': dataset[i]['image'],
                        'matched_answer_prefix_ids': tokens[i][:length],
                        'shuffled_answer_source_index': j,
                        'shuffled_answer_prefix_ids': tokens[j][:length],
                        'full_reference_token_count': len(tokens[i]),
                        'reference_sha256': hashlib.sha256(answers[i].encode()).hexdigest()})
    value = {'state': 'CPU preparation only; not trained or evaluated',
             'purpose': 'Controlled prompt-only versus answer-prefix calibration candidate. Matched versus shuffled arms have exactly equal extra text-token counts and the same reference-token multiset.',
             'frozen_source_audit_sha256': sha(AUDIT / 'prompt-only-source-audit.json'),
             'source_dataset_sha256': sha(dataset_path),
             'tokenizer_sha256': {p.name: sha(p) for p in [model / 'tokenizer.json', model / 'tokenizer_config.json']},
             'seed': 20261204, 'examples': 128, 'extra_tokens_per_example': length,
             'original_text_tokens': 3873, 'additional_text_tokens': 128 * length,
             'new_text_token_total': 3873 + 128 * length,
             'generation': 'No teacher generation. Only existing ShareGPT4V calibration references; no evaluation answers.',
             'intended_assembly': 'Reuse verified original image tensors and original input_ids. Concatenate the recorded text-token prefix after the cached assistant header, extend attention_mask by ones, retain image_grid_thw/pixel_values unchanged. No EOS is appended to truncated prefixes.',
             'execution_gate': 'Do not launch until current A4 joint-equal loss control is reviewed, a reference loss is frozen, and same-loss/same-budget arms plus cost measurement are registered.',
             'records': records}
    OUT.mkdir(exist_ok=False)
    (OUT / 'answer-prefix-recipes.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps({k: value[k] for k in ['state', 'examples', 'extra_tokens_per_example', 'additional_text_tokens', 'new_text_token_total']}))


if __name__ == '__main__':
    main()
