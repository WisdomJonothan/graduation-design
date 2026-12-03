"""Create a source-isolated MASQuant copy with six explicit grouped A4 activation call sites."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


LINEAR = Path("quantize/int_linear.py")
HELPER = Path("quantize/mas_contiguous64_activation.py")
MANIFEST = "contiguous64-source-manifest.json"
PACKAGE_DIRS = ("models", "quantize", "lm_eval")
PACKAGE_SUFFIXES = {".py", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".jinja", ".jinja2", ".txt"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree_digest(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def source_paths(author):
    files = list(author.glob("*.py"))
    files += [
        p
        for directory in PACKAGE_DIRS
        for p in (author / directory).rglob("*")
        if p.is_file() and p.suffix in PACKAGE_SUFFIXES and "__pycache__" not in p.parts
    ]
    return sorted(p.relative_to(author) for p in files)


def patch_linear(original):
    # Edit six author calls, retaining their complete masked/epsilon expressions and evaluation order.
    source = original.decode("utf-8")
    lines = source.splitlines(keepends=True)
    (cls,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "QuantLinear"
    ]
    callsites = {}
    for method, prefix in (("forward_mas_train", "input_"), ("forward_mas_infer", "q_input_")):
        (fn,) = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method]
        for modality in ("audio", "vision", "text"):
            sites = []
            for stmt in ast.walk(fn):
                if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                    continue
                target = stmt.targets[0]
                if not isinstance(target, ast.Name) or target.id != prefix + modality:
                    continue
                for call in ast.walk(stmt.value):
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == "self"
                        and call.func.attr == "act_quantizer"
                    ):
                        sites.append(call)
            if len(sites) != 1:
                raise ValueError(f"Expected exactly one author {method}/{modality} activation call")
            idx = sites[0].lineno - 1
            anchor = "self.act_quantizer("
            if lines[idx].count(anchor) != 1:
                raise ValueError(f"Unexpected call layout at author int_linear.py:{idx+1}")
            replacement = f'quantize_activation(self.act_quantizer, "{modality}", '
            lines[idx] = lines[idx].replace(anchor, replacement)
            callsites[f"{method}/{modality}"] = idx + 1
    anchor = "from quantize.quantizer import UniformAffineQuantizer"
    imports = [i for i, line in enumerate(lines) if line.strip() == anchor]
    if len(imports) != 1:
        raise ValueError("Expected the original isolated quantizer import")
    eol = "\r\n" if "\r\n" in source else "\n"
    lines.insert(
        imports[0] + 1, "from quantize.mas_contiguous64_activation import quantize_activation" + eol
    )
    patched = "".join(lines)
    ast.parse(patched)
    return patched.encode("utf-8"), callsites


def build_overlay(author_dir, destination):
    author = Path(author_dir).resolve()
    dest = Path(destination).resolve()
    if dest == author or dest in author.parents or author in dest.parents:
        raise ValueError("The overlay must be outside the author source tree")
    sources = {p.as_posix(): (author / p).read_bytes() for p in source_paths(author)}
    if not all(
        key in sources
        for key in ("main.py", "quantize/masquant.py", "quantize/quantizer.py", LINEAR.as_posix())
    ):
        raise ValueError("Incomplete author calibration source")
    if HELPER.as_posix() in sources:
        raise ValueError("The source already contains a contiguous64 patch")
    original = {k: digest(v) for k, v in sources.items()}
    sources[LINEAR.as_posix()], calls = patch_linear(sources[LINEAR.as_posix()])
    sources[HELPER.as_posix()] = Path(__file__).with_name(HELPER.name).read_bytes()
    overlay = {k: digest(v) for k, v in sources.items()}
    manifest = {
        "mode": "W4A4 contiguous64 split_scales, original initialization",
        "original_int_linear_sha256": original[LINEAR.as_posix()],
        "grouped_int_linear_sha256": overlay[LINEAR.as_posix()],
        "helper_sha256": overlay[HELPER.as_posix()],
        "author_tree_sha256": tree_digest(original),
        "overlay_tree_sha256": tree_digest(overlay),
        "author_files": original,
        "files": overlay,
        "author_activation_call_lines": calls,
    }
    if dest.exists():
        saved = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
        actual = {p.as_posix(): digest((dest / p).read_bytes()) for p in source_paths(dest)}
        if saved != manifest or overlay != actual:
            raise ValueError(f"Source or overlay changed since registration at {dest}")
        return manifest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "overlay"
        staged.mkdir()
        for name, data in sources.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (staged / MANIFEST).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staged, dest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    details = build_overlay(args.author, args.output)
    print(json.dumps({k: details[k] for k in ("mode", "author_tree_sha256", "overlay_tree_sha256")}))
