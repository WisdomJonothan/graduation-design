"""Freeze the matched author-loss ablation after the normalized full candidate."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def main():
    import torch
    parent=Path('/homeB/wujiaheng');project=Path('/homeC/wujiaheng/masquant-repro')
    sys.path.insert(0,str(parent/'masquant-train-modal64-20261204'))
    from factorial_common import read,digest,save,verify_training,MAP,MAP_SHA
    cal=parent/'masquant-train-modal64-20261204';candidate=parent/'masquant-normalized-modal-full-20261204';work=parent/'masquant-author-loss-modal-full-20261204'
    profile,registration,trained=verify_training(cal,project);bank=read(cal/'factorial-cmc-done.json');reference=read(candidate/'registered.json')
    assert profile['loss']=='author_half' and profile['order']=='modal' and profile['activation_bits']==4
    assert bank['verified'] and bank['scales_sha256']==trained['checkpoint_sha256'] and digest(Path(bank['cmc']))==bank['cmc_sha256']
    work.mkdir(exist_ok=True);(work/'tmp').mkdir(exist_ok=True);(work/'fit').mkdir(exist_ok=True);(work/'plans').mkdir(exist_ok=True)
    assert not (work/'registered.json').exists() and digest(MAP)==MAP_SHA
    mapping=torch.load(MAP,map_location='cpu',weights_only=True);original=mapping['metadata']
    mapping['metadata']={'scale_sha256':trained['checkpoint_sha256'],'cmc':bank['cmc'],'rebound_without_refitting':True,'ordering_origin_file_sha256':MAP_SHA,'ordering_origin_metadata':original}
    target=work/'fixed-order-bound.pt';torch.save(mapping,target);checked=torch.load(target,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,checked['mappings'][name][kind]) if torch.is_tensor(v) else v==checked['mappings'][name][kind] for name,entry in mapping['mappings'].items() for kind,v in entry.items())
    fit=read(candidate/'fit/widths.json');fit.update(scale_sha256=trained['checkpoint_sha256'],mapping_sha256=digest(target),scope='Fixed identical group64-modal orders, A4 calibration, author loss; no width or order fitting');save(work/'fit/widths.json',fit)
    parts=reference['parts']
    for name,part in parts.items():
        if part['dataset']=='textvqa':
            destination=work/'plans'/(name+'.json');shutil.copyfile(part['plan'],destination);part['plan']=str(destination)
        if part['dataset']=='ocrbench':part['cap_mib']=22500
    spec={'scope':'Full same-bit/same-order/same-CMC-storage author-loss ablation of normalized-modal calibration; not an independently selected new winner',
          'registered_at':time.strftime('%F %T'),'calibration_stage':str(cal),'profile':profile,'rank_ratio':.2,'scales':trained['checkpoint'],'smoothing_sha256':trained['checkpoint_sha256'],
          'cmc':bank['cmc'],'cmc_sha256':bank['cmc_sha256'],'mapping':str(target),'mapping_sha256':digest(target),'ordering_origin_sha256':MAP_SHA,'permutation_tensors_unchanged':True,'parts':parts,'zero_weight_mask':False,
          'comparison_candidate_work':str(candidate),'candidate_registered_sha256':digest(candidate/'registered.json'),
          'selection_timing':'Registered after candidate TextVQA5000 answers were available (63.912); ablation full answers not yet generated; earlier 128-question author-loss development score63.515625 was known',
          'primary_comparison':'Normalized candidate minus author-loss A4 modal calibration, TextVQA5000; paired image-cluster bootstrap20000 seed20261204; OCRBench1000 secondary',
          'memory_note':'OCR cap22500 from the candidate memory-only recovery; no prompt/image/EOS or scoring change'}
    save(work/'registered.json',spec);print(str(work/'registered.json'),flush=True)


if __name__=='__main__':main()
