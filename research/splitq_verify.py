"""Verify SplitQ calibration data and exercise a one-layer author calibration."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np
import torch

from splitq.calibration.trainer import calibrate, seed_everything
from splitq.config import load_config
from splitq.models.adapter import load_model


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--work", type=Path, required=True)
    args.add_argument("--model", type=Path, required=True)
    args.add_argument("--device", default="cpu")
    parser = args.parse_args()
    work = parser.work.resolve()
    source = json.loads((work / "selection.json").read_text())
    config = load_config(work / "SplitQ/configs/qwen2_5_vl.yaml", {
        "model_path": str(parser.model), "data_path": source["source_path"], "image_folder": str(work / "images"),
        "output_dir": str(work / "smoke-one-layer"), "device": parser.device,
    })
    raw = Path(config.data_path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["source_sha256"]
    rows = json.loads(raw)
    indices = np.random.default_rng(config.seed).permutation(len(rows))[:config.nsamples].tolist()
    assert indices == source["indices"] and len(indices) == 256
    observed = json.loads((work / "local-verified.json").read_text())
    verified = {r["name"]: r for r in observed}
    for i in indices:
        name = rows[i]["image"]
        image = work / "images" / name
        assert hashlib.sha256(image.read_bytes()).hexdigest() == verified[name]["sha256"]
        with Image.open(image) as data:
            assert list(data.size) == verified[name]["size"]
            data.load()
    report = {"count": len(indices), "source_sha256": source["source_sha256"], "config": config.to_dict()}
    (work / "default-inputs-verified.json").write_text(json.dumps(report, indent=2))
    print(f"Verified exact seed-{config.seed} image selection for {len(indices)} author samples", flush=True)

    torch.set_num_threads(12 if parser.device == "cpu" else 4)
    config.nsamples, config.epochs = 4, 1
    seed_everything(config.seed)
    bundle = load_model(config)
    bundle.decoder.layers = torch.nn.ModuleList([bundle.decoder.layers[0]])
    manifest = calibrate(config, bundle)
    assert manifest["architecture"]["num_layers"] == 1
    print("SplitQ one-layer smoke complete", flush=True)


if __name__ == "__main__":
    main()
