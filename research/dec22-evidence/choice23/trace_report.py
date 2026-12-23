"""Audit only complete subexperiments. Run from any directory with Python >=3.8."""
from pathlib import Path as P
import json,math,collections
H=P(__file__).resolve().parent
import ab_report as ab
def get(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def lines(f):return [json.loads(l) for l in f.read_text(encoding='utf-8-sig').splitlines()]
def publish(fname,data):
 dest=H/fname
 temp=H/(fname+'.tmp')
 temp.write_text(data+'\n',encoding='utf8');temp.replace(dest)
def loc(r):
 i,j=r['free_first'],r['candidate_first']
 if r['free']['ids']==r['yes']['ids']:return 'identical'
 if i==r['yes']['words']:return 'at_end'
 if i==r['free']['words']:return 'shorter'
 return ('before' if i<j else 'at' if i==j else 'after')
def final(r,mode):
 v=r['results'][mode]; assert len(v)==2
 assert [t['goal'] for t in v]==['A','B']
 assert all(t['correct']==(t['pred']==t['goal']) and math.isfinite(t['gap']) for t in v)
 return all(x['correct'] for x in v)
def hard(folder,arm):
 records=lines(folder/'hard.jsonl')
 assert len(records)==get(folder/'hard_done.json')['n']==20 and get(folder/'hard_done.json')['arm']==arm
 fixed=get(H/'foils.json')
 assert all(all(r[k]==x for k,x in z.items()) for r,z in zip(records,fixed))
 result={}
 for case,n in [('small',9),('real',11)]:
  q=[v for v in records if v['case']==case]
  assert len(q)==n
  p=H/('ab-'+case+'-'+arm)
  before={}
  if (p/'done.json').exists():
   for r in lines(p/'rows.jsonl'):
    before[r['id'],r['side']]={t['goal']:t['pred'].strip() for t in r['results']}
  same=0;by=[]
  for r in q:
   if before:
    same+=int(before[r['id'],r['side']]=={t['goal']:t['pred'] for t in r['results']['original']})
   by.append(dict(id=r['id'],side=r['side'],qid=r['qid'],original=final(r,'original'),error=final(r,'error'),equal_char_len=len(r['goal'])==len(r['foil'])))
  result[case]=dict(n=n,original=sum(x['original'] for x in by),error=sum(x['error'] for x in by),
    lost=sum(x['original'] and not x['error'] for x in by),gained=sum(not x['original'] and x['error'] for x in by),
    invalid=sum(x['pred'] not in ('A','B') for r in q for tests in r['results'].values() for x in tests),
    orig_reproduced=same if before else None,records=by)
 return result
def compare(folder,arm,case,pts):
 meta=get(folder/'done.json')
 rows=lines(folder/'rows.jsonl')
 plan={r['id']:r for r in get(H.parent/case/'dev.json')}
 old=ab.archive(case,arm,plan)
 assert meta['case']==case and meta['arm']==arm
 assert len(rows)==meta['n']==2*len(plan) and len({(r['id'],r['side']) for r in rows})==len(rows)
 xs=[]
 for r in rows:
  k,s=r['id'],r['side'];p=plan[k]
  assert r['case']==case and r['source']==p['inputs'][s] and r['first_match']
  z=r['yes'];v=r['no'];f=r['free']
  assert z['text']==p[s] and z['ended'] and v['ended']
  for a in (z,v,f):
   assert len(a['ids'])==len(a['greedy'])==len(a['logp'])==len(a['rank'])
   assert all(math.isfinite(x) for x in a['logp'])
  assert f['ids']==f['greedy']
  j=r['candidate_first']; i=r['free_first']
  assert z['ids'][:j]==v['ids'][:j] and z['ids'][j]!=v['ids'][j] and z['greedy'][j]==v['greedy'][j]
  assert z['greedy'][:i+1]==f['ids'][:i+1]
  stable=None if not old else f['text']==old[k]['pred_'+s]
  off=None
  if case=='real' and arm in ab.REF and stable:
   qid=p['qids']['ab'.index(s)]
   off=pts[arm][qid]<pts[ab.REF[arm]][qid]
  xs.append(dict(id=k,side=s,correct=r['accepted'],stable=stable,official_drop=off,loc=loc(r),rank_before=z['mean_no_stop']>v['mean_no_stop'],
        rank_end=z['mean_with_stop']>v['mean_with_stop'],different_j=z['greedy'][j] not in (z['ids'][j],v['ids'][j]),
        target_rank=z['rank'][i] if i<len(z['ids']) else None,tie=(z['ties'][i]>1 if i<len(z['ids']) else False),
        beats_actual=z['mean_with_stop']>f['mean_with_stop'] if f['ended'] else None))
 def cut(q):
  return dict(n=len(q),positions=dict(collections.Counter(x['loc'] for x in q)),rank_before=sum(x['rank_before'] for x in q),
    rank_end=sum(x['rank_end'] for x in q),changed=sum(x['rank_before']!=x['rank_end'] for x in q),
    ended=sum(x['beats_actual'] is not None for x in q),beats_actual=sum(x['beats_actual'] is True for x in q),
    ties=sum(x['tie'] for x in q),other_at_contrast=sum(x['different_j'] for x in q))
 return dict(n=len(xs),original_same=sum(x['stable'] is True for x in xs) if old else None,all=cut(xs),
  errors=cut([x for x in xs if not x['correct']]),correct=cut([x for x in xs if x['correct']]),official_drop=cut([x for x in xs if x['official_drop']]),rows=xs)
def paired(info):
 result={}
 for case in ab.CASES:
  for arm,teacher in ab.REF.items():
   ident='trace-'+case+'-'
   s=ident+arm
   if not all(ident+x in info['trace'] for x in (teacher,arm)):continue
   ref={(r['id'],r['side']):r for r in lines(H/(ident+teacher)/'rows.jsonl')}
   q=lines(H/s/'rows.jsonl');stat={(r['id'],r['side']):r for r in info['trace'][s]['rows']}
   saved=[];skipped=0;eligible=0;counter=0
   for z in q:
    key=(z['id'],z['side']);r=ref[key];a=stat[key]
    assert r['source']==z['source'] and z['yes']['ids']==r['yes']['ids']
    if not (r['accepted'] and not z['accepted']):continue
    eligible+=1
    if r['free']['ids']!=r['yes']['ids']:skipped+=1;continue
    path=z['yes'];i=z['free_first']; assert i<len(path['ids'])
    miss=[k for k,(target,guess) in enumerate(zip(path['ids'],path['greedy'])) if target!=guess and not {target,guess}<= {151643,151645}]
    assert miss and miss[0]==i
    saved.append(dict(id=key[0],side=key[1],correct=path['text'],free=z['free']['text'],step=i+1,
                      at_end=i==path['words'],rank=path['rank'][i],tied=path['ties'][i]>1,
                      disagreements=[j+1 for j in miss],official_down=a['official_drop']))
   result[s]=dict(eligible=eligible,skipped=skipped,n=len(saved),stop=sum(t['at_end'] for t in saved),
                  second=sum(t['rank']==2 and not t['tied'] for t in saved),tie=sum(t['tied'] for t in saved),
                  one=sum(len(t['disagreements'])==1 for t in saved),rows=saved)
 return result

def report():
 pts=ab.points(); info={'foils':{},'trace':{}}
 labels=ab.ARMS
 for arm in labels:
  x=H/('trace-small-'+arm)
  if (x/'hard_done.json').exists():info['foils'][arm]=hard(x,arm)
 for case in ab.CASES:
  for arm in labels:
   k='trace-'+case+'-'+arm;f=H/k
   if (f/'done.json').exists():info['trace'][k]=compare(f,arm,case,pts)
 md=['# 换掉干扰项与逐步复算','', '仅汇总整组写完并通过输入、题数与回放检查的记录。难题对照可以先于同组逐步复算完成。','',
 '## 换成第一批量化模型写出的错误答案','',
 '前后均交换 A、B 顺序，要求同一张图两次都选对。样本由第一批 MASQuant 的历史错误固定，9 张数字图加 11 张浮点满分但该量化版得零分的照片。不同版本均看同一批选项。','',
 '| 版本 | 图片 | 张数 | 原干扰项通过 | 换干扰项通过 | 由对变错 | 由错变对 | 原两次选择复现张数 | 无效输出次数 |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for a,d in info['foils'].items():
  for c,x in d.items():
   md.append('| '+' | '.join(map(str,[labels[a],ab.CASES[c]]+[x[v] if x[v]!=None else '待核对' for v in ('n','original','error','lost','gained','orig_reproduced','invalid')]))+' |')
 if not info['foils']:md.append('\n等待第一组完成。')
 md+=['','原干扰项复现核对要求两次输出字母逐一相同。错答长度和语义也会改变，不能把所有差异都归于视觉信息。','',
 '## 按原始问题逐步回放','',
 '真实照片先按至少三位标注者接受的写法核对，另在已有正式分数的 128 张上列出相对各自浮点的降分题。仅复现原自由回答时沿用旧正式得分。候选比较用平均对数概率。含结束的版本将两个可接受停止符的概率相加。','',
 '| 数据 | 版本 | 总张数 | 原自由回答复现 | 自由答错 | 错题中目标胜过配对项 | 计入停止后胜过配对项 | 计入停止后胜过实际错答 / 自然结束 |','|---|---|---:|---:|---:|---:|---:|---|']
 for k,x in info['trace'].items():
  _,c,a=k.split('-');q=x['errors']
  md.append('| '+' | '.join(map(str,[ab.CASES[c],labels[a],x['n'],x['original_same'] if x['original_same']!=None else '无旧记录',q['n'],q['rank_before'],q['rank_end'],str(q['beats_actual'])+' / '+str(q['ended'])]))+' |')
 if not info['trace']:md.append('\n等待第一组完成。')
 md+=['','数字图首次走错位置按写完后续写、提前停止、早于区分位、区分位、晚于区分位分类。真实照片的不同写法不直接当作原因。逐题位置、并列和正式降分题见[统计文件](trace_report.json)。']
 info['paired']=paired(info)
 md+=['','## 浮点写对而量化写错的第一步','',
 '仅保留原浮点生成完整复现标准词序列、量化自由回答未通过对应写法检查的图。两边看到的原始输入一致。在参考答案前文上逐步记录每个位置的选择，包含应结束的位置。名次按得分严格更高的项数加一计算，并列单列。真实图中严格写法与正式得分不同。','',
 '| 数据与版本 | 严格新增错误 | 排除浮点其他写法 | 可比较 | 写完后没停 | 正确项独居第二 | 正确项并列 | 正确前文下仅一处选错 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for k,v in info['paired'].items():
  _,name,model=k.split('-')
  md.append('| '+' | '.join(map(str,[ab.CASES[name]+' '+ab.ARMS[model]]+[v[tag] for tag in ['eligible','skipped','n','stop','second','tie','one']]))+' |')
 md+=['','正确前文需要参考答案。仅一处选错说明在提供正确前文时其余步骤能跟上，不代表找到了可自动纠错的方法。']
 publish('trace_report.json',json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
 publish('trace_report.md','\n'.join(md))
 print('hard cohorts',len(info['foils']),'traces',len(info['trace']))
if __name__=='__main__':report()

