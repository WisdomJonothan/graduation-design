"""Onset-weighted calibration stage.

Identical to the registered B0 normalized-modal64 A4 stage (same model, same
128-sample cache, same optimizer/epochs/arguments) except that the block-wise
reconstruction loss up-weights the final prompt token (the answer-onset
position) by ONSET_LAMBDA.  Produces mas_parameters.pth only; inference code
is unchanged.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

BASE = Path('/homeB/wujiaheng')
PROJECT = Path('/homeC/wujiaheng/masquant-repro')
NORM_DIR = BASE / 'masquant-normalized-modal64-a4-20261204'
AUTHOR = PROJECT / 'author/masquant'

ANCHOR = 'loss = (text_diff.sum() / text_count + (quant_diff * image_mask).sum() / vision_count) * 0.5'
PATCH_TEMPLATE = '''_w = torch.ones(quant_diff.shape[:2], device=quant_diff.device, dtype=quant_diff.dtype)
                                _tm = text_mask[..., 0].long()
                                _last = (_tm * torch.arange(_tm.shape[1], device=_tm.device)).max(dim=1).values
                                _w[torch.arange(_w.shape[0], device=_w.device), _last] = {lam}
                                _w = _w.unsqueeze(-1)
                                loss = ((text_diff * _w).sum() / text_count + (quant_diff * image_mask * _w).sum() / vision_count) * 0.5'''


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--lambda', dest='lam', type=float, required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    stage = Path(args.stage)
    out = Path(args.output)

    sys.path.append(str(NORM_DIR))
    sys.path.append(str(BASE / 'masquant-train-group64-20261203'))
    import launch_train_modal64 as modal
    base = modal.base
    import prepare_normalized_overlay as pno

    if stage.exists() and (stage / 'source').exists():
        raise SystemExit(f'stage exists: {stage}')
    stage.mkdir(parents=True, exist_ok=True)
    author, dest = AUTHOR.resolve(), (stage / 'source').resolve()
    manifest = pno.build_overlay(author, dest, 'modal')

    mas = dest / 'quantize/masquant.py'
    text = mas.read_text(encoding='utf8')
    if text.count(ANCHOR) != 1:
        raise SystemExit('anchor count != 1')
    lam = repr(float(args.lam))
    text = text.replace(ANCHOR, PATCH_TEMPLATE.format(lam=lam))
    import ast
    ast.parse(text)
    mas.write_text(text, encoding='utf8')

    cwd = stage / 'runtime'
    (cwd / 'cache').mkdir(parents=True, exist_ok=True)
    link = cwd / 'cache' / base.CACHE
    cache = author / 'cache' / base.CACHE
    if not link.exists():
        link.symlink_to(cache)
    frozen = {
        'scope': 'onset-weighted normalized-modal64 A4 calibration; inference unchanged',
        'lambda': float(args.lam), 'anchor': ANCHOR,
        'overlay_sha256': {k: sha(dest / k) for k in manifest['files']},
        'author_source_sha256': {k: sha(dest / k) for k in ['main.py', 'quantize/int_linear.py']},
        'cache_sha256': base.CACHE_SHA,
        'author_arguments': base.author_args(PROJECT, out / 'training'),
        'activation_bits': 4, 'weight_bits': 4, 'order': 'modal',
        'mapping': str(modal.MAPPING), 'mapping_sha256': modal.MAPPING_SHA,
        'torch_allocator_cap_mib': base.CAP_MIB,
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    (stage / 'registration.json').write_text(json.dumps(frozen, indent=2) + '\n')

    os.chdir(cwd)
    device = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(base.CAP_MIB * 2 ** 20 / device.total_memory, 0)
    print(f'[onset] GPU {device.name} lambda={args.lam} stage={stage}', flush=True)

    sys.path.insert(0, str(dest))
    sys.path.insert(0, str(BASE / 'masquant-normalized-modal64-a4-20261204'))  # not needed but keeps parity

    import models.int_qwen_vl_layer as layer_module
    from quantize.int_linear import QuantLinear
    from quantize.mas_contiguous64_activation import bind_orders

    mapping = torch.load(modal.MAPPING, map_location='cpu', weights_only=True)['mappings']
    original = layer_module.QuantQwenDecoderLayerV2
    bound = []

    def constructor(*a, **kw):
        index = kw['layer_idx']
        layer = original(*a, **kw)
        count = 0
        for name, module in layer.named_modules():
            if not isinstance(module, QuantLinear):
                continue
            key = f'model.language_model.layers.{index}.{name}'
            entry = mapping[key]
            dev = module.weight.device
            if name.endswith('down_proj'):
                base.require(torch.equal(entry['text'], entry['image']), 'Expected text fallback')
            bind_orders(module.act_quantizer, entry['text'].to(dev), entry['image'].to(dev))
            count += 1
        base.require(count == 7, 'Wrong decoder projection coverage')
        bound.append(index)
        return layer

    layer_module.QuantQwenDecoderLayerV2 = constructor

    import main as author_module
    print('[onset] main module:', author_module.__file__, flush=True)
    print('[onset] argv:', base.author_args(PROJECT, out / 'training'), flush=True)

    def fail_debug(*a, **k):
        raise FloatingPointError('author pdb.set_trace reached')

    import pdb
    pdb.set_trace = fail_debug
    t0 = time.time()
    author_module.main_entry(base.author_args(PROJECT, out / 'training'))
    print(f'[onset] done in {time.time()-t0:.1f}s bound_layers={len(bound)}', flush=True)


if __name__ == '__main__':
    main()
