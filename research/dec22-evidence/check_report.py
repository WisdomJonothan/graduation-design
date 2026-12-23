"""Offline consistency checks for the results reported in docs/32-dec22-diagnosis.md."""
from review_next import P,load,orig,scan,replay
def check():
    doc=load('real128_score.json')
    assert doc['n']==128
    for ref,k,case,n,m,l,g in [
        ('bf','mas','real',43,37,9,3),('splitbf','split','real',44,43,5,4),
        ('bf','mas','small',64,56,8,0),('splitbf','split','small',64,63,1,0)]:
        x,y=(orig(case,arm) for arm in (ref,k))
        assert x.keys()==y.keys() and len(x)==64 and all(x[i]['inputs']==y[i]['inputs'] for i in x)
        for arm,dd in [(ref,x),(k,y)]:
            matches={r['id']:r for r in load(case+'/dev.json')}
            assert dd.keys()==matches.keys()
            for i,r in dd.items():
                assert r['inputs']==matches[i]['inputs']
                for j,s in enumerate('ab'):
                    pred=r['pred_'+s]
                    if case=='real':
                        d=doc['answers'][arm][str(matches[i]['qids'][j])]
                        assert d['pred']==pred and r['ok_'+s]==d['strict']
                    else:
                        assert (pred==matches[i][s])==r['ok_'+s]
                assert r['pair']==(r['ok_a'] and r['ok_b'])
        a,b=({i for i,v in t.items() if v['pair']} for t in (x,y))
        assert (len(a),len(b),len(a-b),len(b-a))==(n,m,l,g)
        assert all((y[i]['d_'+s]>0 if s=='a' else y[i]['d_'+s]<0) for i in x for s in 'ab' if x[i]['ok_'+s] and not y[i]['ok_'+s])
    for k,d in doc['answers'].items():
        assert len(d)==128
        assert abs(sum(z['score'] for z in d.values())*100/128-doc['scores'][k])<.000051
    status=load('next_status.json')
    assert not status['failed']
    for j,v in [(0,60),(6,57),(13,59),(20,58),(27,58),(35,61)]:
        name='small-L'+str(j)
        m=scan('small',j,P('scan22',name))
        assert m==status['scan'][name] and m['after']==v
    for ref,k in [('bf','mas'),('splitbf','split')]:
        if k in status['replay']:
            assert replay(ref,k)==status['replay'][k]
    archive=load('archive_check.json')
    for k,total,suffix in [('mas',1101,364),('split',451,93)]:
        t=archive[k]['all']['down']
        assert t['n']==sum(t['shapes'].values())==total and t['word_end_n']==suffix
        assert archive[k]['other_images']['n']==4789
    print('Verified four matched comparisons, 128-image scores, six scans, archived counts and',len(status['replay']),'replay pairs.')
if __name__=='__main__':check()
