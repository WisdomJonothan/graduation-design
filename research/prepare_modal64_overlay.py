"""Reuse the six audited author call replacements; retain original main/trainer files."""
import hashlib
import json
from pathlib import Path
import sys


def build_overlay(author_dir, destination):
    from prepare_contiguous64_overlay import source_paths,patch_linear,tree_digest
    author,dest=Path(author_dir).resolve(),Path(destination).resolve()
    if author == dest or author in dest.parents or dest in author.parents:
        raise ValueError('Use an independent source overlay')
    files={p.as_posix():(author/p).read_bytes() for p in source_paths(author)}
    original={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    files['quantize/int_linear.py'],sites=patch_linear(files['quantize/int_linear.py'])
    # The import name remains compatible with the verified recorder, while the manifest identifies the new helper.
    files['quantize/mas_contiguous64_activation.py']=Path(__file__).with_name('mas_modal64_activation.py').read_bytes()
    changed={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    manifest={'mode':'W4A4 frozen modality ordering, group64 in training and inference',
              'author_tree_sha256':tree_digest(original),'overlay_tree_sha256':tree_digest(changed),
              'author_files':original,'files':changed,'author_activation_call_lines':sites,
              'original_int_linear_sha256':original['quantize/int_linear.py'],
              'grouped_int_linear_sha256':changed['quantize/int_linear.py'],
              'helper_sha256':changed['quantize/mas_contiguous64_activation.py']}
    marker=dest/'modal64-source-manifest.json'
    if dest.exists():
        if json.loads(marker.read_text())!=manifest or any(hashlib.sha256((dest/k).read_bytes()).hexdigest()!=v for k,v in changed.items()):
            raise ValueError('Prepared overlay changed')
    else:
        dest.mkdir(parents=True)
        for k,v in files.items():
            p=dest/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v)
        marker.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
