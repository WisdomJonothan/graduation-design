"""Build a second matched image set and four prespecified runs from the existing probe."""
from pathlib import Path as P
def emit(n,s):
    compile(s,n,'exec')
    P(n).write_text(s,encoding='utf8')
def get(n):return P(n).read_text(encoding='utf-8-sig')
s=get('real_prepare.py').replace("cache=P('real');cache.mkdir(exist_ok=True)","cache=P('real_next');cache.mkdir(exist_ok=True)\nassert not (cache/'dev.json').exists()")
a=s.index('dev=eligible[:64]');b=s.index('for i,r in enumerate(dev):')
s=s[:a]+"""old=json.loads(P('real/dev.json').read_text())
assert len(eligible)==192 and [r['qids'] for r in old]==[r['qids'] for r in eligible[:64]]
dev=eligible[64:]
assert len(dev)==128
assert len({q for r in old+dev for q in r['qids']})==384
assert len({records[q]['image_id'] for r in old+dev for q in r['qids']})==384
assert len({r['question'] for r in old+dev})==192
def pixel(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
seen=set()
for r in old:
 z=torch.load(P('real',r['id']+'.pt'),weights_only=True,map_location='cpu')
 seen.update(pixel(z[k]['pixel_values']) for k in 'ab')
print('prior distinct pixel tensors',len(seen),flush=True)
assert len(seen)==128
"""+s[b:]
s=s.replace('  data[k]=b',"""  px=pixel(b['pixel_values'])
  assert px not in seen
  seen.add(px)
  r.setdefault('pixels',{})[k]=px
  data[k]=b""")
emit('confirm27_prepare.py',s)
s=get('real_probe.py').replace("P('real/dev.json')","(HOME/'real_next/dev.json')").replace("HOME/'real'/","HOME/'real_next'/").replace('len(rows)==64','len(rows)==128')
assert "HOME/'real_next'/" in s
# No answer candidates or full-sequence scoring for this question. Keep the same free generation.
s=s[:s.index('   scores=[]')]+s[s.index('  result.update(pair='):]
s=s[:s.index('  result.update(pair=')]+"""  result.update(pair=result['ok_a'] and result['ok_b'])
"""+s[s.index('  results.append'):]
s=s.replace(",sign=rate('sign'),D=mean(r['D'] for r in items)","")
emit('confirm27_probe.py',s)
q=get('scan_queue.py').replace("P('scan22')","P('confirm27')").replace('scan-worker','confirm27-worker').replace("key.split('-')[0]+'_probe.py'","'confirm27_probe.py'")
q=q[:q.index('def jobs():')]+"""def jobs():
 for a in ('mas','mas2'):
  for j in (-1,27):yield a+('-base' if j<0 else '-L27'),a,j
"""+q[q.index('def free():'):]
q=q.replace(" if P('STOP').exists():break"," if P('STOP').exists():break\n if not P('real_next/dev.json').exists():time.sleep(20);continue")
emit('confirm27_queue.py',q)
