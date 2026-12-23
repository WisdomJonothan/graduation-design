import json,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
def run(mode):
    out={}
    for arm in ('author','mean','bt25'):
        rows=[]
        for group in ('draw1-seed3','draw2-seed4'):
            d=root/f'{mode}-{group}-{arm}'
            if not (d/'diagnostic-summary.json').exists(): return False
            a=list(map(json.loads,(d/'diagnostic.jsonl').read_text().splitlines()))
            assert [r['index'] for r in a]==list(range(128))
            if mode=='cross':
                assert all(r['test_draw']!=group.split('-')[0] for r in a)
                other='draw2-seed4' if group.startswith('draw1') else 'draw1-seed3'
                b=list(map(json.loads,(root/f'free-{other}-{arm}'/'diagnostic.jsonl').read_text().splitlines()))
                assert [r['ref_ids'] for r in a]==[r['ref_ids'] for r in b]
            rows.extend(a)
        if arm=='author': base=rows
        assert [r['ref_ids'] for r in rows]==[r['ref_ids'] for r in base]
        def stats(ix):
            return dict(n=len(ix),same=sum(rows[i]['normalized'] for i in ix),
                first_diff_and_final_diff=sum(not rows[i]['first_match'] and not rows[i]['normalized'] for i in ix),
                stopped=sum(rows[i]['ended'] for i in ix),
                gain=sum(rows[i]['normalized'] and not base[i]['normalized'] for i in ix),
                loss=sum(not rows[i]['normalized'] and base[i]['normalized'] for i in ix))
        out[arm]=dict(all=stats(range(256)),without_none=stats([i for i,r in enumerate(rows) if not r['ref_none']]),
            by_type=[stats(list(range(j,256,4))) for j in range(4)],by_model=[stats(range(j,j+128)) for j in (0,128)])
        print(arm,out[arm]['all'],out[arm]['without_none'],[r['same'] for r in out[arm]['by_type']],flush=True)
    (root/f'{mode}-paired.json').write_text(json.dumps(out,indent=2))
    return True
assert run('free')
if '--watch' in sys.argv:
    for _ in range(1440):
        if run('cross'):break
        time.sleep(60)
else:run('cross')
