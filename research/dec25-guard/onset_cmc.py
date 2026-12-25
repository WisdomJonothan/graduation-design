"""Build the author whitening/CMC bank for the onset-calibrated scales.

Uses the same core builder and the same dense BF16 teacher as the B0 arms;
only the scale checkpoint (mas_parameters.pth) differs.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('/homeB/wujiaheng')
ROOT = Path('/homeC/wujiaheng/masquant-repro')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    args = ap.parse_args()

    sys.path.append(str(BASE / 'masquant-train-group64-20261203'))
    import build_train_contiguous64_cmc as core
    from qwen_vl_layout import projection_shapes

    model = ROOT / 'models' / core.MODEL
    shapes = projection_shapes(core.read(model / 'config.json'))
    assert len(shapes) == 252
    stats = core.active_scales(args.checkpoint, shapes)
    short = {m: {k: v for k, v in stats[m].items() if k != 'rows'} for m in ('text', 'vision')}
    print(json.dumps({'active_scale_stats': short}), flush=True)
    assert all(s['zeros'] == s['nonfinite'] == 0 for s in short.values()), 'zero/nonfinite active scales'

    cache = ROOT / 'author/masquant/cache' / core.VISION_CACHE
    assert cache.is_file()
    attempt = args.stage / 'cmc-attempts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    attempt.mkdir(parents=True, exist_ok=False)
    ckpt_sha = core.digest(args.checkpoint)
    spec = {
        'scope': 'Fresh author vision-only whitening and unquantized CMC factors for onset-calibrated W4A4 scales.',
        'initialization': 'Original BF16 128 text-vision raw activation statistics; no warm start.',
        'training_registration_sha256': core.digest(args.stage / 'registration.json') if (args.stage / 'registration.json').is_file() else 'n/a',
        'scales': str(args.checkpoint), 'scales_sha256': ckpt_sha,
        'vision_cache': str(cache), 'vision_cache_sha256': core.digest(cache),
        'mother_rank_ratio': .2, 'quant_cmc': 0,
        'runtime_bf16_cmc_bytes': core.INFER_BYTES,
        'teacher': 'Dense BF16 before QuantLinear conversion; original image-mask Gram of X/S_v; author FP64 SVD.',
        'quantize_state_in_cmc': 'Only author W4 per-output quantizer on S_t W in the residual; no activation quantizer.',
        'projection_count': 252, 'visual_cmc_count': 216,
    }
    full = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': ckpt_sha}
    t0 = time.time()
    core.build(args.stage, ROOT, attempt, full, shapes, spec)
    print(f'[cmc] done in {time.time()-t0:.1f}s attempt={attempt}', flush=True)


if __name__ == '__main__':
    main()
