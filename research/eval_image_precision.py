"""Diagnostic intervention: A8 only on the masked image branch of CMC projections."""

import argparse
import hashlib
from pathlib import Path
import sys
import types


def install_image_precision(modules, bits):
    """Wrap configured quantizers; preserve text/decode/down-projection quantization."""
    if bits not in (4, 8):
        raise ValueError(bits)
    counts = {"image_calls": 0, "other_calls": 0, "projections": 0}
    for name, module in modules:
        if name.endswith(".down_proj"):
            continue
        counts["projections"] += 1

        def install_one(live):
            quantizer = live.act_quantizer
            configured = quantizer.forward
            phase, prefill = 0, False

            def start(_module, inputs):
                nonlocal phase, prefill
                phase = 0
                prefill = inputs[0].shape[1] != 1

            def forward(self, value):
                nonlocal phase
                image = prefill and phase == 1
                phase += 1
                counts["image_calls" if image else "other_calls"] += 1
                previous = self.n_bits
                assert previous == 4
                try:
                    self.change_n_bits(bits if image else 4)
                    return configured(value)
                finally:
                    self.change_n_bits(previous)

            def finish(_module, _inputs, _result):
                # Slow=3, fast=1; fast validation first calls fast then the slow shadow (=4).
                assert phase == 3 if prefill else phase in (1, 3, 4)
                assert quantizer.n_bits == 4

            live.register_forward_pre_hook(start)
            live.register_forward_hook(finish)
            quantizer.forward = types.MethodType(forward, quantizer)

        install_one(module)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--image-abits", type=int, choices=(4, 8), required=True)
    intervention, remaining = parser.parse_known_args()
    if "--fast-decode" not in remaining or "--verify" not in remaining:
        parser.error("The diagnostic requires --fast-decode --verify for configured modality branches and smoke checks")
    sys.argv = [sys.argv[0], *remaining]
    import eval_budget as base

    original_configure = base.configure
    original_verify = base.verify_generation
    original_write = base.write_json
    counters = None

    def configure(*args, **kwargs):
        nonlocal counters
        modules = original_configure(*args, **kwargs)
        counters = install_image_precision(modules, intervention.image_abits)
        assert counters["projections"] == 216
        return modules

    def verify(model, *args, **kwargs):
        fingerprints = []

        def collect(_module, _inputs, logits):
            values = logits[:, -1].float().detach().cpu().numpy().tobytes()
            fingerprints.append(hashlib.sha256(values).hexdigest())

        handle = model.lm_head.register_forward_hook(collect)
        try:
            record = original_verify(model, *args, **kwargs)
        finally:
            handle.remove()
        assert len(fingerprints) == 8
        record["text_only"]["last_token_logits_sha256"] = fingerprints[4:]
        return record

    def write(path, data):
        if Path(path).name in ("budget-run.json", "done.json"):
            data = {**data, "image_branch_activation_bits": intervention.image_abits,
                    "text_and_decode_activation_bits": 4, "down_projection_activation_bits": 4,
                    "image_precision_scope": "Masked prefill image branch of the 216 CMC projections",
                    "mode": f"Diagnostic W4; image branch A{intervention.image_abits}, text/decode/down A4 simulation",
                    "precision_intervention_counts": dict(counters)}
        original_write(path, data)

    base.configure, base.verify_generation, base.write_json = configure, verify, write
    base.main()


if __name__ == "__main__":
    main()
