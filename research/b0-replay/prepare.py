from pathlib import Path
s=Path("prepare_only18.py").read_text()
exec(s.split('groups=read(')[0])
groups=read(root/'experiment-2-six-pair-progress.json')['pairs']
assert len(groups)==6
for g in groups:
 d=Path('b0-replay')/g
 (d/'out').mkdir(parents=True,exist_ok=True)
 if g=='draw1-seed2':
  w=Path('/homeB/wujiaheng/masquant-normalized-modal-full-20261204')
  a=read(w/'registered.json')
  a.update(scales_sha256=a['smoothing_sha256'],runtime_work=str(w),fit_dir='fit')
 elif g in ('draw2-seed2','draw2-seed3'):
  a=read(root/'experiment-2-draw2-extension'/g.split('-')[1]/'registered.json')['arms']['mean-high']
 else:
  a=read(root/'experiment-2-screening'/(g+'-mean')/'registered.json')['arms']['mean']
 for k in ('scales','cmc','mapping'):assert Path(a[k]).is_file(),a[k]
 w=Path(a['runtime_work'])/a['fit_dir']/'widths.json'
 assert w.exists(),w
 print(g,a.get('rank',a.get('rank_ratio')),groups[g]['scores']['mean'])
 (d/'registered.json').write_text(json.dumps({'arms':{'mean':a}}))
 exec(('if True:\n'+s[s.index(" (d/'plan.json')"):]).replace("paths(g,'author')","paths(g,'mean')").replace("['all']['base']","['scores']['mean']"))
