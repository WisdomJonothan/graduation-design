"""CPU audit of the pinned upstream VL loader and cached calibration prompts."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

PROJECT = Path('/homeC/wujiaheng/masquant-repro')
OUT = Path('/homeB/wujiaheng/masquant-token-weight-audit-20261204')
UPSTREAM = OUT / 'upstream-custom_dataset-3d32ae4.py'
CURRENT = PROJECT / 'author/masquant/custom_dataset.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vision_branch(path):
    tree = ast.parse(path.read_text())
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
               and isinstance(n.test, ast.Compare)
               and any(isinstance(c, ast.Constant) and c.value == 'text-vision'
                       for c in n.test.comparators)]
    assert len(matches) == 1
    return matches[0]


def normalized_body(node):
    body = copy.deepcopy(node.body)
    for item in body:
        if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name)
                and t.id in ('dataset_json', 'prefix_path') for t in item.targets):
            item.value = ast.Constant(value='PATH_ONLY')
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def main():
    torch.set_num_threads(2)
    original, current = vision_branch(UPSTREAM), vision_branch(CURRENT)
    assert normalized_body(original) == normalized_body(current)
    paths = {}
    for node in current.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('dataset_json', 'prefix_path'):
                    paths[target.id] = ast.literal_eval(node.value)
    dataset_path = Path(paths['dataset_json'])
    dataset = json.loads(dataset_path.read_text())
    cache_path = PROJECT / 'author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache'
    cache = torch.load(cache_path, map_location='cpu', weights_only=False, mmap=True)
    processor = AutoProcessor.from_pretrained(PROJECT / 'models/Qwen2.5-VL-3B-Instruct', local_files_only=True)
    suffix = processor.tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
    result = []
    for i, saved in enumerate(cache):
        source = dataset[i]
        user = [c['value'] for c in source['conversations'] if c['from'] == 'human'][-1]
        answer = [c['value'] for c in source['conversations'] if c['from'] == 'gpt'][-1]
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': paths['prefix_path'] + source['image']},
            {'type': 'text', 'text': user.replace('<image>', '').replace('\n', '')}]}]
        # Match the original loader: one tuple containing one conversation.
        batch = (messages,)
        text = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(batch)
        # Installed Transformers returns a list for this batched template. The
        # upstream extra list would nest it; normalize only this API container.
        processor_text = text if isinstance(text, list) else [text]
        actual = processor(text=processor_text, images=images, videos=videos, padding=True, return_tensors='pt')
        comparisons = {key: torch.equal(saved[key], actual[key])
                       for key in ['input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw']}
        ids = saved['input_ids'][0].tolist()
        assert ids[-len(suffix):] == suffix
        assert all(comparisons.values()), (i, comparisons)
        result.append({'index': i, 'image': source['image'], 'reference_answer_characters': len(answer),
                       'nonempty_reference_answer': bool(answer.strip()), 'cached_four_tensors_equal_reprocessed_source': comparisons,
                       'ends_at_assistant_header': True})
        if (i + 1) % 16 == 0:
            print('verified', i + 1, flush=True)
    output = {'verified': True, 'scope': 'Original pinned upstream text-vision AST equals active branch after only the two path assignments are normalized. Reprocessed the original first 128 source image/user prompts and compared all four input tensors with the frozen cache. No assistant answer body is inserted by this loader.',
              'upstream_commit': '3d32ae427eec57166ea67f3018cd4568be84496f',
              'source_sha256': {str(p): sha(p) for p in [UPSTREAM, CURRENT, dataset_path, cache_path]},
              'samples': len(result), 'assistant_header_token_ids': suffix, 'matched_fields': ['input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw'],
              'audit_api_adapter': 'Keep template-returned text list flat for installed Transformers; original upstream loader source remains unchanged.',
              'upstream_branch_lines': [original.lineno, original.end_lineno],
              'records': result,
              'interpretation': 'Prompt-only calibration is verified for this pinned code/cache. This audit does not establish that adding assistant tokens improves quantized generation.'}
    (OUT / 'prompt-only-source-audit.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'verified': True, 'samples': len(result), 'assistant_header': suffix}), flush=True)


if __name__ == '__main__':
    main()
