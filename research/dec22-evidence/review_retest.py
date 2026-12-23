"""Check each second calibration sample against its own unmodified baseline."""
from review_next import P,load,readrows,orig,sys,os,time,json
def check(case,j):
    name=case+('-base' if j<0 else '-L'+str(j))
    d=P('retest22',name)
    if d.with_suffix('.failed').is_file():return 'failed',None
    if not (d/'done.json').is_file():return 'pending',None
    m=load(d/'done.json')
    assert (m['arm'],m['layer'],m['all']['n'])==('mas2',j,64)
    x=readrows(d/'rows.jsonl')
    f=orig(case,'bf')
    assert len(f)==64 and f.keys()==x.keys()
    assert all(f[i]['inputs']==x[i]['inputs'] for i in f)
    matches={i for i,r in x.items() if r['pair']}
    assert len(matches)==round(m['all']['pair']*.64)
    return 'finished',matches
def main():
    t=dict(finished=[],pending=[],failed=[],scores={})
    for case in ['small','real']:
        scores=t['scores'][case]={}
        base=None
        for j in [-1,0,35]:
            name='base' if j<0 else 'L'+str(j)
            state,s=check(case,j)
            t[state].append(case+'-'+name)
            if s is None:continue
            scores[name]=dict(correct_pairs=len(s))
            if j<0:base=s
            elif base is not None:
                scores[name].update(net=len(s)-len(base),recovered=sorted(s-base),new_losses=sorted(base-s))
    tmp=P('retest.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(t,indent=2)+chr(10),encoding='utf8')
    tmp.replace('retest_status.json')
    print('finished',len(t['finished']),'failed',t['failed'],'left',len(t['pending']),flush=True)
    return bool(t['pending'])
if __name__=='__main__':
    for _ in range(1440):
        if not main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(30)
