"""Create an isolated equal-coefficient control from audited calibration helpers."""
from pathlib import Path
import ast
import hashlib
import json


def once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def main():
    w=Path(__file__).resolve().parent;source=w/'sources';hashes={}
    text=(source/'prepare_normalized_overlay.py').read_text();start=text.index('def patch_loss(data):');end=text.index('GLOBAL_HELPER=')
    function='''def patch_loss(data):
    source=data.decode('utf8')
    anchor='                                loss = (text_diff.sum() + vision_diff.sum()) / total_mask'
    if source.count(anchor)!=1:raise ValueError('Expected unique VL alpha-loss reduction')
    replacement='                                loss = (text_diff.sum() + (quant_diff * image_mask).sum()) / total_mask'
    source=source.replace(anchor,replacement)
    ast.parse(source)
    return source.encode('utf8')


'''
    text=text[:start]+function+text[end:]
    for a,b in [('per-modality mean MAE, native BF16; grouping ','joint equal-coefficient MAE, native BF16; grouping '),('0.5*(mean_abs_error_text+mean_abs_error_vision)','(sum_abs_error_text+sum_abs_error_vision)/(text_count+vision_count)'),('normalized-source-manifest.json','joint-equal-source-manifest.json'),('normalized_masquant_sha256','joint_equal_masquant_sha256')]:text=text.replace(a,b)
    ast.parse(text);(w/'prepare_normalized_overlay.py').write_text(text)
    text=(source/'launch_train_normalized.py').read_text()
    for a,b in [('Loss normalization diagnostic, original initialization; not claimed author default.','Joint equal-coefficient control, original initialization; distinct from the public-code0.5 loss.'),('0.5*(Et/dt+Ev/dv), native BF16 reductions','(Et+Ev)/(dt+dv), native BF16 reductions'),("'vision_loss_coefficient':'per-modality mean, equal'","'vision_loss_coefficient':1.0"),('reference=(error.masked_select(text).mean()+error.masked_select(image).mean())*.5','reference=(error.masked_select(text).sum()+error.masked_select(image).sum())/(text.sum()+image.sum())'),('equal average of separate text/vision means','joint equal-coefficient MAE'),('independent_fp32_modal_mean','independent_fp32_joint_equal')]:text=once(text,a,b)
    ast.parse(text);(w/'launch_train_joint_equal.py').write_text(text)
    text=(source/'factorial_common.py').read_text();text=once(text,'PROFILES={',"PROFILES={\n 'masquant-joint-equal-modal64-a4-20261204':{'activation_bits':4,'order':'modal','loss':'joint_equal','artifact_volume':'homeC'},")
    anchor=" else:\n  require(r['order']==profile['order'] and r['loss']=='0.5*(Et/dt+Ev/dv), native BF16 reductions','Wrong normalized-loss arm')"
    replacement=" elif profile['loss']=='joint_equal':\n  require(r['order']=='modal' and r['loss']=='(Et+Ev)/(dt+dv), native BF16 reductions' and r['vision_loss_coefficient']==1.0,'Wrong joint equal-coefficient control')\n  require(len(read(stage/'normalization-smoke.json')['checks'])==4,'Missing independent equal-coefficient smoke checks')\n else:\n  require(r['order']==profile['order'] and r['loss']=='0.5*(Et/dt+Ev/dv), native BF16 reductions','Wrong normalized-loss arm')"
    text=once(text,anchor,replacement);ast.parse(text);(w/'factorial_common.py').write_text(text)
    for name in ['prepare_normalized_overlay.py','launch_train_joint_equal.py','factorial_common.py']:hashes[name]=hashlib.sha256((w/name).read_bytes()).hexdigest()
    hashes['sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')}
    (w/'harness-derivation.json').write_text(json.dumps(hashes,indent=2)+'\n');(w/'arm.json').write_text(json.dumps({'activation_bits':4,'order':'modal'},indent=2)+'\n');print(json.dumps(hashes),flush=True)


if __name__=='__main__':main()
