"""Reproduce the explicit A/B swap audit using only completed local predictions."""
from pathlib import Path
from collections import Counter
import json
import math

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CASES = {'small':'低分辨率数字图', 'real':'真实照片', 'real_next':'另取真实照片'}
ARMS = {'bf':'MAS 浮点', 'mas':'MAS 第一批', 'mas2':'MAS 第二批',
        'splitbf':'SplitQ 浮点', 'split':'SplitQ 双路 4 位'}
REF = {'mas':'bf','mas2':'bf','split':'splitbf'}
SIDES = 'ab'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rows(folder):
    return [json.loads(s) for s in (folder/'rows.jsonl').read_text(encoding='utf-8-sig').splitlines()]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def archive(case,arm,plan):
    if case=='real_next':
        if arm not in ('mas','mas2'):
            return None
        folder = BASE/'confirm27'/(arm+'-base')
    elif arm=='mas2':
        folder = BASE/'retest22'/(case+'-base')
    else:
        folder = BASE/(case+'_runs')/arm
    data = rows(folder)
    done = read(folder/'done.json')
    old = {x['id']:x for x in data}
    require(len(data)==len(old)==len(plan)==done['all']['n'] and set(old)==set(plan),str(folder))
    require(done['arm']==arm and done['layer']==-1,str(folder))
    for key, row in old.items():
        require(row['inputs']==plan[key]['inputs'] and row['pair']==(row['ok_a'] and row['ok_b']),key)
        if 'sign' in row:
            require(row['sign']==(row['d_a']>0>row['d_b']),key)
    return old

def points():
    answers=read(BASE/'real128_score.json')['answers']
    pts={a:{int(k):v['score'] for k,v in r.items()} for a,r in answers.items()}
    pts['mas2']={int(k):v for k,v in read(BASE/'real128_ablation.json')['retest22/real-base']['per_question'].items()}
    for a,scores in pts.items():
        require(len(scores)==128 and scores.keys()==pts['bf'].keys(),a)
    return pts

def image_result(r,plan,case,arm,old,pts):
    key,k=r['id'],r['side']
    item=plan[key]
    require(k in SIDES and len(k)==1 and case==r['case'] and r['source']==item['inputs'][k],key)
    tests=r['results']
    require([t['order'] for t in tests]==['ab','ba'],key)
    preds=[]
    for test in tests:
        ans=test['pred'].strip()
        label='AB'[test['order'].index(k)]
        require(test['goal']==label and test['correct']==(ans==label),key)
        require(test['valid']==(ans in ('A','B')) and math.isfinite(test['ab_gap']),key)
        preds.append(ans)
    n=sum(t['correct'] for t in tests)
    require((n==2)==r['both'],key)
    qid=None if case=='small' else item['qids'][SIDES.index(k)]
    original=old[key] if old else {}
    d=original.get('d_'+k)
    margin=None if d is None else (1 if k=='a' else -1)*d
    free=original.get('ok_'+k)
    score=refscore=None
    if case=='real':
        score=pts[arm][qid]
        if arm in REF:
            refscore=pts[REF[arm]][qid]
    return dict(id=key,side=k,qid=qid,target=item[k],other=item['b' if k=='a' else 'a'],
                answer=original.get('pred_'+k),free_ok=free,candidate_margin=margin,
                candidate_ok=None if margin is None else margin>0,
                official=score,reference=refscore,down=None if refscore is None else score<refscore-1e-8,
                picks=preds,raw_picks=[t['pred'] for t in tests],goals=[t['goal'] for t in tests],
                valid=[t['valid'] for t in tests],hits=n,invalid=sum(not t['valid'] for t in tests),
                ab_gaps=[t['ab_gap'] for t in tests])

def group(xs):
    hits=Counter(x['hits'] for x in xs)
    invalid=sum(x['invalid'] for x in xs)
    both_valid=sum(x['invalid']==0 for x in xs)
    same_a=sum(x['picks']==['A','A'] for x in xs)
    same_b=sum(x['picks']==['B','B'] for x in xs)
    forced=sum(min(x['ab_gaps'])>0 for x in xs)
    opposite=sum(max(x['ab_gaps'])<0 for x in xs)
    require(same_a+same_b==sum(x['hits']==1 and not x['invalid'] for x in xs),'position count')
    return dict(n=len(xs),both=hits[2],once=hits[1],neither=hits[0],correct=2*hits[2]+hits[1],
                same_a=same_a,same_b=same_b,both_valid=both_valid,invalid_images=len(xs)-both_valid,
                invalid_picks=invalid,forced_both=forced,forced_neither=opposite,
                gap_tie_images=sum(0 in x['ab_gaps'] for x in xs),
                original_order=sum(x['picks'][0]==x['goals'][0] for x in xs),
                reversed_order=sum(x['picks'][1]==x['goals'][1] for x in xs))

def audit(folder,case,arm,plan,pts):
    old=archive(case,arm,plan)
    meta=read(folder/'done.json')
    xs=[image_result(r,plan,case,arm,old,pts) for r in rows(folder)]
    by={(x['id'],x['side']):x for x in xs}
    require(len(xs)==len(by)==len(plan)*2==meta['n'] and set(by)=={(i,k) for i in plan for k in SIDES},folder)
    all_images=group(xs)
    require(meta['arm']==arm and meta['case']==case and meta['both']==all_images['both'] and
            meta['correct']==all_images['correct'] and meta['invalid']==all_images['invalid_picks'],folder)
    pairs=[[by[i,k] for k in SIDES] for i in plan]
    pair_stats=dict(n=len(pairs),
        all_four=sum(all(t['hits']==2 for t in twins) for twins in pairs),
        exactly_one_image=sum(sum(t['hits']==2 for t in twins)==1 for twins in pairs),
        neither_image=sum(not any(t['hits']==2 for t in twins) for twins in pairs),
        invalid_pairs=sum(any(t['invalid'] for t in twins) for twins in pairs),
        free_both=None if not old else sum(all(t['free_ok'] for t in twins) for twins in pairs))
    comparison=dict(free_ok=None if not old else sum(x['free_ok'] for x in xs))
    if old:
        comparison.update(free_good=group([x for x in xs if x['free_ok']]),
                          free_bad=group([x for x in xs if not x['free_ok']]))
    if old and case!='real_next':
        hit_wrong=[x for x in xs if x['candidate_ok'] and not x['free_ok']]
        rankpairs=[twins for twins in pairs if all(t['candidate_ok'] for t in twins)]
        missed=[twins for twins in rankpairs if not all(t['free_ok'] for t in twins)]
        comparison.update(candidate_ok=sum(x['candidate_ok'] for x in xs),
            rank_ok_free_bad=group(hit_wrong),
            rank_ok_free_good=group([x for x in xs if x['candidate_ok'] and x['free_ok']]))
        pair_stats.update(rank_both=len(rankpairs),rank_both_free_miss=len(missed),
            rank_both_free_miss_all_four=sum(all(t['hits']==2 for t in twins) for twins in missed))
    if case=='real' and arm in REF:
        sub=[x for x in xs if x['down']]
        comparison.update(official_down=group(sub),official_down_rank_ok=sum(x['candidate_ok'] for x in sub),
            official_down_qids=[x['qid'] for x in sub])
    return dict(arm=arm,case=case,images=all_images,pairs=pair_stats,comparison=comparison,
                clock=next((x for x in xs if x['qid']==35113),None),records=xs)

def show(n):
    return '—' if n is None else str(n)

def ratio(a,b):
    return '—' if not b else str(a)+'/'+str(b)

def report(data):
    lines=['# 明列 A、B 两个选项后，换个顺序还能答对吗？','',
           '同图问两次，第二次只交换选项顺序。每次只生成一个词元，去掉两端空白后仅接受大写 A 或 B。格式不符计错，不从分母剔除。原自由问答和候选打分保留旧提示，本次提示改为要求选字母，衡量的是不同能力。','',
           '数字图和第一批真实照片各 64 对、128 张，另取真实照片 128 对、256 张。每对两图问法相同、正确答案不同，两图互为干扰。不同模型和校准批次共用图片。只有完成标记、答卷条数、图像与选项核验全部通过的组才列入。','',
           '## 逐张结果','',
           '| 数据 | 模型 | 张数 | 两次都对 | 只对一次 | 两次都错 | 原顺序答对 | 交换后答对 | 一直选 A | 一直选 B | 格式有误的图 | 格式错误次数 / 全部作答 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(vals):
        lines.append('| '+' | '.join(show(x).replace('|','&#124;').replace('\n',' ') for x in vals)+' |')
    def labels(g):
        return [CASES[g['case']],ARMS[g['arm']]]
    groups=list(data['complete'].values())
    for g in groups:
        v=g['images']
        row(labels(g)+[v[x] for x in ('n','both','once','neither','original_order','reversed_order','same_a','same_b','invalid_images')]+[ratio(v['invalid_picks'],2*v['n'])])
    lines+=['','两次都对、只对一次和两次都错合计为全部图片。一直选同一字母只统计两次都按格式作答的图，这些图恰好对一次。单题连续选择同一字母还不足以判定模型整体偏爱某一位置。','',
            '## 两张图一起比较','',
            '| 数据 | 模型 | 总对数 | 原候选两张排对 | 自由回答两张都对 | 换序四次全对 | 仅一张两次都对 | 两张都未通过 | 有格式问题的对数 | 原候选两张排对但自由未全对，现四次全对 / 该类对数 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        p=g['pairs']
        row(labels(g)+[p.get(x) for x in ('n','rank_both','free_both','all_four','exactly_one_image','neither_image','invalid_pairs')]+[ratio(p.get('rank_both_free_miss_all_four'),p.get('rank_both_free_miss'))])
    lines+=['','原候选比较只看本图参考答案比配对图片答案的平均逐词对数概率是否更大，未计结束符。自由回答在数字图上严格匹配目标字符，在真实图上忽略大小写、合并空格后匹配至少三位标注者认可的写法。换序四次全对要求两张图各两次都答对。另取照片的旧记录只保留了两批 MAS 自由回答。空白项用“—”表示缺记录或没有符合条件的样本。','',
            '## 自由回答和换序作答在哪些图上表现不同','',
            '这里比较两种任务下同一张图的表现，换序通过要求两次都对。选项里已经写出正确答案，不能把两种成绩之差当成原问答模型的提分。','',
            '| 数据 | 模型 | 自由答对且换序通过 | 自由答对但换序未通过 | 自由答错但换序通过 | 两项都未通过 |',
            '|---|---|---:|---:|---:|---:|']
    for g in groups:
        c=g['comparison']
        if 'free_good' not in c:continue
        ok,bad=c['free_good'],c['free_bad']
        row(labels(g)+[ok['both'],ok['n']-ok['both'],bad['both'],bad['n']-bad['both']])
    lines+=['','## 原候选排对、自由回答却错的图','',
            '| 数据 | 模型 | 原候选排对张数 | 原自由答对张数 | 排对却写错张数 | 现在两次都对 | 只对一次 | 两次都错 | 有格式问题的图 | 仅比较 A 与 B 分数时两次都对 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        c=g['comparison']
        if 'rank_ok_free_bad' not in c:continue
        v=c['rank_ok_free_bad']
        row(labels(g)+[c['candidate_ok'],c['free_ok']]+[v[x] for x in ('n','both','once','neither','invalid_images','forced_both')])
    lines+=['','最后一列按字母 A、B 的分数二选一，分数相同不计正确，单独检查格式是否影响结果。其余换序统计均直接看实际生成。','',
            '## 真实图片中量化后正式分数下降的题','',
            '这里按逐题 TextVQA 正式得分和各自运行环境的浮点分数比较。它允许部分得分，与上表的严格匹配分开统计。','',
            '| 模型 | 失分题数 | 原候选排对 | 现在两次都对 | 只对一次 | 两次都错 | 有格式问题的图 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        c=g['comparison']
        if 'official_down' not in c:continue
        v=c['official_down']
        row([ARMS[g['arm']],v['n'],c['official_down_rank_ok'],v['both'],v['once'],v['neither'],v['invalid_images']])
    lines+=['','## 数字图举例','',
            '两个例子都取第一批量化模型曾经答错的图。表中 A、B 列标的是交换前给出的选项文字。','',
            '| 样本 | 模型 | 标准答案 | 选项 A | 选项 B | 自由回答 | 原顺序输出 | 换序输出 | 两次都对 |',
            '|---|---|---|---|---|---|---|---|---|']
    for key,side in [('dev-room-02','a'),('dev-year-08','b')]:
        for g in groups:
            if g['case']!='small':continue
            x=next(t for t in g['records'] if t['id']==key and t['side']==side)
            choices=[x['target'],x['other']]
            if side=='b':choices.reverse()
            row([key+' '+side,ARMS[g['arm']],x['target']]+choices+[x['answer']]+[u or '空白' for u in x['picks']]+['是' if x['hits']==2 else '否'])
    lines+=['','## 第 35113 题，时钟显示几点？','',
            '目标为 10:10，干扰项为 4:34。原顺序应选 B，交换后应选 A。选项里没有量化模型自己曾写出的 11:11 或 12:30。','',
            '| 模型 | 自由回答 | 原候选排对 | 原顺序输出 | 换序输出 | 两次都对 |','|---|---|---|---|---|---|']
    for g in groups:
        x=g['clock']
        if x:
            row([ARMS[g['arm']],x['answer'],'是' if x['candidate_ok'] else '否']+[u or '空白' for u in x['picks']]+['是' if x['hits']==2 else '否'])
    lines+=['','## 覆盖范围','',f'已计入 {len(groups)} 组。尚未取得完整本地记录的组不作零分处理。','',
            '依据包括各组的 [A/B 生成程序](ab.py)、[逐图核对记录](ab_report.json)、[正式评分](../real128_score.json)及[第二批校准评分](../real128_ablation.json)。']
    return '\n'.join(lines)+'\n'

def main():
    pts=points()
    data={'complete':{},'missing_local':[]}
    for case in CASES:
        entries=read(BASE/case/'dev.json')
        plan={r['id']:r for r in entries}
        require(len(plan)==len(entries)==(128 if case=='real_next' else 64),case)
        for arm in ARMS:
            key='ab-'+case+'-'+arm
            folder=HERE/key
            if not all((folder/n).is_file() for n in ['done.json','rows.jsonl']):
                data['missing_local'].append(key)
                continue
            g=audit(folder,case,arm,plan,pts)
            data['complete'][key]=g
            print(key,g['images']['both'],g['pairs']['all_four'],g['images']['invalid_picks'])
    for ext,buf in [('json',json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'),('md',report(data))]:
        dest=HERE/('ab_report.'+ext)
        temp=dest.with_suffix('.'+ext+'.tmp')
        temp.write_text(buf,encoding='utf-8')
        temp.replace(dest)

if __name__=='__main__':
    main()

