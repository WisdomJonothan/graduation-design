from pathlib import Path as P
s=P('cached_probe.py').read_text(encoding='utf-8-sig')
q=P('choice23')
for mode in ('ab','trace'):
 p=q/(mode+'.inc')
 if not p.exists():continue
 body=p.read_text(encoding='utf-8-sig')
 src=s[:s.index(' if opt.layer>=0:')]+body+'\n'+s[s.index("\nif opt.arm in ('bf','split','splitbf'):"):]
 src=src.replace('HOME=P(__file__).resolve().parent','HOME=P(__file__).resolve().parent.parent\nsys.path.insert(0,str(HOME))').replace("out=opt.output.resolve()","out=(P(__file__).resolve().parent/opt.output).resolve()")
 src=src.replace("ap.add_argument('--layer',type=int,default=-1)","ap.add_argument('--case', choices=['small','real','real_next'],required=True)")
 compile(src,mode,'exec')
 (q/(mode+'.py')).write_text(src,encoding='utf-8')

