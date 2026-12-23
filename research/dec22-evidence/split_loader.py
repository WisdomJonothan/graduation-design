"""Load the audited Dec 3 SplitQ all4 checkpoint in its original environment.

Use /homeB/wujiaheng/masquant-splitq-stage-20261202/.eval-venv/bin/python
in a dedicated worker with one CUDA_VISIBLE_DEVICES entry. Pass a local Qwen
model path. Do not cast the returned model: its mixed-precision factors and
biases are required by the calibrated implementation. The model accepts the
same four cached input tensors as BF16/MASQuant. For fresh image prefixes the
wrapper regenerates the multimodal position metadata required by this version
of Transformers. Model calls and generation use native CUDA BF16 autocast.

The checkpoint was calibrated for 256 samples and 15 epochs. This intervention
changes only the isolated branch to W4A4 before fusion, retaining the original
CWS and MAC factors. SDPA is native to this worker. Compare each method with
its own reference under matched preprocessing and decoding.
"""

from dataclasses import replace
from functools import wraps
from pathlib import Path
import json
import sys

BASE = Path("/homeB/wujiaheng")
STAGE = BASE / "masquant-splitq-stage-20261202"
AUDIT = BASE / "masquant-splitq-all4-full-20261203"
REFERENCE = BASE / "masquant-splitq-bridge128-20261203"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _enable_native_calls(model):
    import torch

    def adapt(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            ids = kwargs.get("input_ids")
            if ids is None:
                ids = args[0] if args else kwargs.get("inputs")
            if (ids is not None and kwargs.get("image_grid_thw") is not None
                    and kwargs.get("position_ids") is None
                    and kwargs.get("mm_token_type_ids") is None):
                # Follow the exact Qwen2.5-VL processor mask for this release,
                # including teacher-forced suffixes appended to input_ids.
                kind = torch.zeros_like(ids)
                kind.masked_fill_(ids == model.config.image_token_id, 1)
                kind.masked_fill_(ids == model.config.video_token_id, 2)
                kwargs["mm_token_type_ids"] = kind
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return fn(*args, **kwargs)
        return run

    model.forward = adapt(model.forward)
    model.generate = adapt(model.generate)
    return model


def load_split(model_path):
    """Restore on logical cuda:0. Returns a Qwen2_5_VLForConditionalGeneration."""
    sys.path[:0] = [str(AUDIT), str(STAGE / "SplitQ/src"), str(STAGE / "lmms-9c030a5")]
    import torch
    import transformers
    import eval_splitq_all4_full as audit
    from splitq import checkpoint
    from splitq.calibration.trainer import seed_everything
    from splitq.models.adapter import load_model
    from splitq.quantization.linear import SplitQLinear

    historical = _json(AUDIT / "textvqa-0.try001/results/run.json")
    if (torch.__version__.split("+")[0] != historical["versions"]["torch"]
            or transformers.__version__ != historical["versions"]["transformers"]):
        raise RuntimeError("Use SplitQ's .eval-venv, not the MASQuant environment")
    root = STAGE / "author-default-w4a4"
    # load_checkpoint will additionally verify checkpoint bytes before fusion.
    manifest = _json(root / "manifest.json")
    registered = _json(REFERENCE / "registered.json")
    if manifest["checkpoint"]["sha256"] != registered["source_checkpoint_sha256"]:
        raise ValueError("SplitQ checkpoint differs from the original all4 experiment")
    if manifest["model_config_sha256"] != checkpoint.model_config_digest(model_path):
        raise ValueError("Base model configuration differs from SplitQ calibration")
    cfg = replace(checkpoint.checkpoint_config(manifest),
                  model_path=str(model_path), device="cuda:0")
    if cfg.family != "qwen2_5_vl" or cfg.dtype != "bfloat16":
        raise ValueError("Expected the Qwen2.5-VL BF16 checkpoint")
    ref = _json(REFERENCE / "isolated-w4a4/fusion-audit.json")["projections"]
    original = {k: getattr(SplitQLinear, k) for k in
                ("__init__", "reparameterize", "_build_cws_weight", "_build_mac_weight")}
    original_bake = checkpoint.bake_layer
    try:
        records = audit.install_fusion_audit()
        seed_everything(cfg.seed)
        bundle = load_model(cfg)
        checkpoint.load_checkpoint(bundle, root, cfg.device)
        audit.verify_fusion(records, ref)
    finally:
        checkpoint.bake_layer = original_bake
        for name, fn in original.items():
            setattr(SplitQLinear, name, fn)
    return _enable_native_calls(bundle.model.eval())
