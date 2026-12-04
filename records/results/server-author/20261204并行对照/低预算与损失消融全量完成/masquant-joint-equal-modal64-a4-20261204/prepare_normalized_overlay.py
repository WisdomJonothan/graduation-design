"""Change only the VL alpha-loss reduction; grouping is a separately registered factor."""
import ast
import hashlib
import json
from pathlib import Path


def patch_loss(data):
    source=data.decode('utf8')
    anchor='                                loss = (text_diff.sum() + vision_diff.sum()) / total_mask'
    if source.count(anchor)!=1:raise ValueError('Expected unique VL alpha-loss reduction')
    replacement='                                loss = (text_diff.sum() + (quant_diff * image_mask).sum()) / total_mask'
    source=source.replace(anchor,replacement)
    ast.parse(source)
    return source.encode('utf8')


GLOBAL_HELPER=b'''"""Author global per-token activation call, without additional grouping."""
def quantize_activation(quantizer, modality, value, *, group_width=64):
    if modality not in ('audio','vision','text'):
        raise ValueError('Unknown route')
    return quantizer(value)
'''


def build_overlay(author_dir,destination,order):
    from prepare_contiguous64_overlay import source_paths,patch_linear,tree_digest
    author,dest=Path(author_dir).resolve(),Path(destination).resolve()
    files={p.as_posix():(author/p).read_bytes() for p in source_paths(author)}
    original={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    files['quantize/masquant.py']=patch_loss(files['quantize/masquant.py'])
    files['quantize/int_linear.py'],calls=patch_linear(files['quantize/int_linear.py'])
    if order=='modal':helper=Path(__file__).with_name('mas_modal64_activation.py').read_bytes()
    elif order=='contiguous':helper=Path('/homeB/wujiaheng/masquant-train-group64-20261203/mas_contiguous64_activation.py').read_bytes()
    elif order=='global':helper=GLOBAL_HELPER
    else:raise ValueError('Unknown registered grouping')
    files['quantize/mas_contiguous64_activation.py']=helper
    changed={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    result={'mode':'joint equal-coefficient MAE, native BF16; grouping '+order,'order':order,
            'loss':'(sum_abs_error_text+sum_abs_error_vision)/(text_count+vision_count)',
            'author_tree_sha256':tree_digest(original),'overlay_tree_sha256':tree_digest(changed),
            'author_files':original,'files':changed,'author_activation_call_lines':calls,
            'original_int_linear_sha256':original['quantize/int_linear.py'],
            'grouped_int_linear_sha256':changed['quantize/int_linear.py'],
            'original_masquant_sha256':original['quantize/masquant.py'],
            'joint_equal_masquant_sha256':changed['quantize/masquant.py'],
            'helper_sha256':changed['quantize/mas_contiguous64_activation.py']}
    if dest.exists():
        if json.loads((dest/'joint-equal-source-manifest.json').read_text())!=result or any(hashlib.sha256((dest/k).read_bytes()).hexdigest()!=v for k,v in changed.items()):raise ValueError('Overlay differs from registration')
    else:
        dest.mkdir(parents=True)
        for k,v in files.items():
            p=dest/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v)
        (dest/'joint-equal-source-manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
