"""Replay the same W4A4 TextVQA prompts with independent prefill and decode banks."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

project = Path('/homeC/wujiaheng/masquant-repro')
local = Path('/homeB/wujiaheng')
sys.path[:0] = [str(local / path) for path in (
    'masquant-equal-a4-20261203', 'masquant-train-group64-20261203',
    'masquant-budget-20261202', 'masquant-stream-infer-20261201',
)] + [str(project), str(project / 'author/masquant')]

import eval_budget as budget
import stream_mas
import textvqa_by_manifest as formal


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(work, output):
    source = work.parent / 'stop-probe'
    plan = source / 'plan.json'
    spec = read(source / 'registered.json')['arms']
    expected = read(plan)
    arms = {code: spec[name] for code, name in [('M', 'mean'), ('B', 'bt25')]}
    for arm in arms.values():
        for key in ('scales', 'cmc', 'mapping'):
            assert budget.sha256(Path(arm[key])) == arm[key + '_sha256']
    base, blend = arms['M'], arms['B']
    maps = [torch.load(arm['mapping'], map_location='cpu', weights_only=True)['mappings']
            for arm in arms.values()]
    assert maps[0].keys() == maps[1].keys()
    for name in maps[0]:
        for modality in ('image', 'text'):
            assert torch.equal(maps[0][name][modality], maps[1][name][modality])
    alt_scales = torch.load(blend['scales'], map_location='cpu', weights_only=True)
    alt_factors = stream_mas.read_cmc(blend['cmc'])['vision']
    original_convert = stream_mas.convert_projection
    original_quantize = stream_mas.mas_quantize_model
    original_evaluate = formal.evaluate_model
    entries = []

    @torch.no_grad()
    def quantize(model, low_rank_adapters, text_scales, vision_scales, audio_scales, args):
        by_object = {id(scale): name for name, scale in text_scales.items()}

        def capture(module, scales, factors):
            name = by_object[id(scales[0])]
            if factors is None:
                assert name.endswith('mlp.down_proj') and name not in alt_factors
                return original_convert(module, scales, factors)
            prefix = 'model.language_model.layers.'
            assert name.startswith(prefix)
            layer, suffix = name[len(prefix):].split('.', 1)
            alt = alt_scales[int(layer)]
            text_scale = alt[suffix + '.text_smooth_scale']
            for mod, reference in zip(('vision', 'audio'), scales[1:], strict=True):
                assert torch.equal(alt[suffix + '.' + mod + '_smooth_scale'], reference.cpu())
            weight = module.weight
            alt_weight = module.weight_quantizer(
                (weight.to(torch.bfloat16) * text_scale.to(weight.device)).to(weight.dtype)
            ).detach().cpu()
            original_convert(module, scales, factors)
            alt_factor = alt_factors[name]
            affected = [('q_weight', alt_weight), ('text_smooth_scale', text_scale),
                        ('Lv', alt_factor['L']), ('Rv', alt_factor['R'])]
            for key, value in affected:
                buffer = getattr(module, key)
                assert buffer.shape == value.shape
                entries.append((buffer, buffer.detach().cpu(), value.to(dtype=buffer.dtype)))

        with patch.object(stream_mas, 'convert_projection', capture):
            result = original_quantize(model, low_rank_adapters, text_scales, vision_scales, audio_scales, args)
        assert len(entries) == 216 * 4
        return result

    def evaluate(model_path, model, out, limit):
        assert limit == 24
        scores = {}
        active = 'M'
        native_generate = model.generate

        @torch.no_grad()
        def switch(code):
            nonlocal active
            if code != active:
                for buffer, mean, mixed in entries:
                    buffer.copy_(mean if code == 'M' else mixed)
                active = code

        for pair in ('MM', 'BB', 'MB', 'BM'):
            stage = out / pair
            stage.mkdir()
            decisions = []
            expecting_start = False

            def before_forward(_model, _args, kwargs):
                nonlocal expecting_start
                position = kwargs['cache_position']
                at_start = int(position[0]) == 0
                assert at_start == expecting_start
                if at_start:
                    decisions.append([pair[0]])
                    expecting_start = False
                    switch(pair[0])
                else:
                    assert position.numel() == 1
                    if len(decisions[-1]) == 1:
                        decisions[-1].append(pair[1])
                    switch(pair[1])

            def generation(*args, **kwargs):
                nonlocal expecting_start
                expecting_start = True
                result = native_generate(*args, **kwargs)
                assert not expecting_start
                return result

            hook = model.register_forward_pre_hook(before_forward, with_kwargs=True)
            try:
                with ExitStack() as stack:
                    for obj, attr in ((model, 'generate'), (formal.adapter.LMMClass, 'generate_until'),
                                      (formal.adapter, 'tqdm'), (formal.pdb, 'set_trace')):
                        stack.enter_context(patch.object(obj, attr, getattr(obj, attr)))
                    model.generate = generation
                    original_evaluate(model_path, model, stage, limit)
            finally:
                hook.remove()
                switch('M')
            assert len(decisions) == 24 and not (stage / 'failures.jsonl').read_text().strip()
            rows = sorted(read_rows(stage / 'per_question_scores.jsonl'), key=lambda row: row['doc_id'])
            assert [r['question_id'] for r in rows] == expected['question_ids']
            tokens = sorted(read_rows(stage / 'token_trace.jsonl'), key=lambda row: row['doc_id'])
            original_dir = source / ('v2-mean' if pair[0] == 'M' else 'v2-bt25')
            archived = sorted(read_rows(original_dir / 'token_trace.jsonl'), key=lambda row: row['doc_id'])
            assert len(tokens) == len(archived) == 24
            for row, prior in zip(tokens, archived, strict=True):
                assert row['input_ids'] == prior['input_ids']
                assert row['output_ids'][0] == prior['output_ids'][0]
                if pair[0] == pair[1]:
                    assert row['output_ids'] == prior['output_ids'], (pair, row['doc_id'])
            scores[pair] = 100 * sum(row['score'] for row in rows) / limit
        mm, bb, mb, bm = (scores[key] for key in ('MM', 'BB', 'MB', 'BM'))
        result = dict(questions=limit, scores=scores, prefill_effect=((bm-mm)+(bb-mb))/2,
                      decode_effect=((mb-mm)+(bb-bm))/2, interaction=bb-bm-mb+mm,
                      same_version_tokens_reproduced=True)
        (out / 'phase-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        for name in ('per_question_scores.jsonl', 'failures.jsonl'):
            (out / name).write_bytes((out / 'MM' / name).read_bytes())
        return result

    argv = ['eval_budget.py', '--root', str(project), '--work', base['runtime_work'],
            '--method', 'group64-modal', '--fit-dir', 'fit', '--dataset', 'textvqa',
            '--rank', '.2', '--fast-decode', '--verify', '--plan', str(plan),
            '--scales', base['scales'], '--cmc', base['cmc'], '--mapping', base['mapping'],
            '--output', str(output), '--gpu-cap-mib', '12800']
    with patch.object(stream_mas, 'mas_quantize_model', quantize), \
         patch.object(formal, 'evaluate_model', evaluate), patch.object(sys, 'argv', argv):
        budget.main()
    assert read(output / 'phase-comparison.json')['same_version_tokens_reproduced']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, required=True)
    opts = parser.parse_args()
    run(opts.work.resolve(), opts.output.resolve())

