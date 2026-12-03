"""Exercise the installed evaluator, author adapter and real processor on CPU."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.project), str(args.project / "author/masquant")]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SCIENCEQA_RUN_ID"] = "processor-test-scripted-generation"
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from models import LMMClass as adapter
    from scienceqa_full_eval import evaluate_model, load

    path = args.project / "models/Qwen2.5-VL-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(path)
    config = AutoConfig.from_pretrained(path)
    config._attn_implementation = "cpu_processor_test"
    original_init = adapter.LMMClass.__init__
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}

    def cpu_init(self, model_path, model):
        original_init(self, model_path, model)
        self.device_map = "cpu"

    class ScriptedModel(torch.nn.Module):
        dtype = torch.bfloat16

        def __init__(self, expected, kind):
            super().__init__()
            self.config = config
            self.expected = expected
            self.kind = kind
            self.calls = []

        def to(self, *args, **kwargs):
            return self

        def generate(self, input_ids, **kwargs):
            prompt = tok.decode(input_ids[0], skip_special_tokens=False)
            name = "Answer with the option's letter from the given choices directly."
            assert name in prompt and "You are a helpful assistant." in prompt
            assert "<|im_start|>assistant" in prompt
            expect_image = self.kind == "image"
            assert ("<|image_pad|>" in prompt) == expect_image
            assert (kwargs.get("image_grid_thw") is not None) == expect_image
            assert (kwargs.get("pixel_values") is not None) == expect_image
            self.calls.append({"has_image": expect_image, "prompt_length": input_ids.shape[1]})
            if len(self.calls) == 2:
                raise FloatingPointError("Injected error to verify scoring and continuation")
            answer = tok.encode(self.expected, add_special_tokens=False) + [tok.eos_token_id]
            return torch.cat([input_ids, input_ids.new_tensor([answer])], dim=1)

    adapter.LMMClass.__init__ = cpu_init
    try:
        for kind in ("image", "text"):
            table, ids = load(kind)
            letter = chr(65 + table["answer"][0].as_py())
            model = ScriptedModel(letter, kind)
            destination = args.output / kind
            report = evaluate_model(str(path), model, destination, limit=2, subset=kind)
            assert report["results"]["scienceqa"]["exact_match,none"] == 0.5
            records = json.loads((destination / "records.json").read_text())
            assert [r["original_doc_id"] for r in records] == ids[:2]
            assert [r["score"] for r in records] == [1, 0]
            progress = [json.loads(t) for t in (destination / "progress.jsonl").read_text().splitlines()]
            assert progress[0]["ended_eos"] and progress[0]["failure"] is None
            assert progress[1]["failure"]["type"] == "FloatingPointError"
            assert progress[1]["prediction"] == ""
            results[kind] = {"calls": model.calls, "scoring": [1, 0], "original_ids": ids[:2]}
    finally:
        adapter.LMMClass.__init__ = original_init
    report = {"kind": "CPU processor and scorer test with scripted tokens", "cases": results}
    (args.output / "verified.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
