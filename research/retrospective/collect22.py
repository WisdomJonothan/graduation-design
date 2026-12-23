"""Rebuild the last section of the experiment ledger from archived question-level results."""
from pathlib import Path as P
import os,json,csv
from collections import Counter
base=P(__file__).resolve().parent
os.chdir(base.parent/'dec22-evidence')
def get(file):
    return json.loads(P(file).read_text(encoding='utf-8-sig'))
def rows(n):
    a=list(map(json.loads,P(n,'rows.jsonl').read_text(encoding='utf-8-sig').splitlines()))
    assert len(a)==len({r['id'] for r in a})==get(P(n,'done.json'))['all']['n']
    assert all(r['pair']==(r['ok_a'] and r['ok_b']) for r in a)
    return a
ledger=[]
def record(stage,name,purpose,setting,result,verdict,*src):
    assert all(P(p).exists() for p in src),src
    ledger.append([stage,name,purpose,setting,result,verdict,' | '.join('research/dec22-evidence/'+str(s) for s in src)])
def paircount(d):
    return sum(v['pair'] for v in d),sum(int(v['ok_'+k]) for v in d for k in 'ab')
def record_base(case,arm):
    p=case+'/'+arm
    a=rows(p)
    paired,individual=paircount(a)
    s=f'两图全对 {paired}/64 对，单张答对 {individual}/128。'
    s+=f'比较给定两答案时，两图选择都对 {sum(r["sign"] for r in a)}/64 对。'
    if case!='real_runs':s+=f'只改装饰时有 {sum(r["flip"] for r in a)} 对改口。'
    else:s+=f'TextVQA 正式规则得 {get("real128_score.json")["scores"][arm]:.2f} 分。'
    desc,q={'runs':('清晰数字图','每图 216 个视觉词元，64 组三图'),'real_runs':('真实照片','同问不同图，64 对，另按 128 题打分'),'small_runs':('低分辨率数字图','缩至 24 个视觉词元，64 组三图')}[case]
    v='各自运行环境的浮点参照。' if arm in ('bf','splitbf') else {'runs':'清晰图较容易，得分接近满分。','real_runs':'自由生成的错误不一定是两答案选反。','small_runs':'缩小图片后再比较生成稳定性。'}[case]
    record('图片对照',desc+'，'+names[arm],dict(runs='只改一位数字或背景，能否按内容改答',real_runs='检查真实照片上的问答损失',small_runs='降低图像分辨率后是否更容易出错')[case],q,s,v,p+'/rows.jsonl',('real128_score.json' if case=='real_runs' else 'small_status.json' if case=='small_runs' else 'status.json'))
names={'bf':'MASQuant 环境 BF16','splitbf':'SplitQ 环境 BF16','mas':'MASQuant 第一批','mas2':'MASQuant 第二批','split':'SplitQ 两路 4 位'}
record('图片对照','开发图与留出图构建','单独改变一个数字或背景，控制图片干扰','128 组三图，价格、年份、门牌、取件码','共 384 张。开发与留出各 64 组。','本轮仅用开发组，另 64 组仍保留。','synthetic/manifest.json','make_pairs.py')
record('运行修复','清晰图首次启动','检查浮点和量化能否读取同一份输入','浮点与 MASQuant 各一次','一次输入和模型所在设备不同，一次加载相对路径失败。修正后重跑。','两次失败均不记作零分。','attempts/bf-cpu.failed','attempts/mas-cache.failed','probe.py')
for case in ('runs','real_runs','small_runs'):
    for arm in ('bf','mas','mas2','splitbf','split'):
        if case!='runs' and arm=='mas2':continue
        record_base(case,arm)
record('运行修复','缩小图像汇总复算','确认结果是否因程序读错字段而改变','低分辨率 4 组，每组 64 对','改为从答卷读取候选分差。两套浮点均 64 对全对，MASQuant 56，SplitQ 63。','汇总错误已修复，未改原始回答。','challenge.py','small_status.json')
record('逐题复核','真实图新增错误与已有错误','区分浮点原本不会和量化后新错','同环境浮点对照，128 张照片，严格匹配','MASQuant 新错 13 张、修正 3 张。SplitQ 新错 7 张、修正 5 张。两者共同新增仅 1 张。','两者都把 orion 写成 beer。共同答错的 21 张里有 20 张原来就错。','real_review.json')
record('逐题复核','恢复正式评分','检查多写内容会扣多少分','128 张照片，按 10 份人工参考重新评分','MASQuant 从 81.41 降至 73.52。SplitQ 从 82.27 降至 79.77。前者 5 次续写合计少 2.66 分，其中 1 个句号未扣分。','逐字匹配比正式评分更严，样本仅用于诊断。','real128_score.json')
for case,c in [('real','真实照片'),('small','低分辨率图')]:
    for k in ('mas','split'):
        d=get('margin_check.json')[case][k]; t=d['changed_margin']
        record('逐题复核',c+'，'+names[k]+' 的候选分差','用两个答案分差变化找出新错题',f'仅看浮点两图全对的 {d["bf_correct"]} 对，取变化最大的四分之一',f'筛出 {t["flagged"]} 对，只找到新增失分 {d["new_errors"]} 对中的 {t["flagged_lost"]} 对。','不足以单靠给定答案的分差来选层。','margin_check.json')
record('逐题复核','低分辨率逐字复查','区分漏看内容和反复输出','只看新增的严格错误','MASQuant 9 张中 4 张写完又继续，2 张途中重复，3 张写错年份。SplitQ 的 1 张为多写一位。','两者都把 24333 写成 243333。','next_status.json','stop_check.json')
for k in ['mas','split']:
    d=get('archive_check.json')[k]
    f=d['all']; a=d['other_images']
    record('逐题复核','历史 5000 题续写，'+names[k],'检查多写内容能否解释大量失分','历史 BF16 对照，再排除本次 128 张图涉及的 211 题',f'全部降分 {f["down"]["n"]} 题，其中保留原答再续写 {f["down"]["word_end_n"]} 题。余下 4789 题中对应为 {a["down"]["n"]} 和 {a["down"]["word_end_n"]} 题。','只描述回答形态，无法由此推算强制缩短会提多少分。','archive_check.json')
record('逐题复核','历史共同续写','看两种方法是否在同一题上出同类错','排除本次图片后 4789 题','共同降分 288 题，两者同时续写 37 题。','只修停止时机无法覆盖全部问题。','archive_check.json')
for case,tag in [('real','真实图'),('small','低分辨率图')]:
    for draw in (1,2):
        group='scan22' if draw==1 else 'retest22'
        if draw==2:
            b=rows('retest22/'+case+'-base')
            pc,ic=paircount(b)
            z=f'两图全对 {pc}/64 对，单张答对 {ic}/128。'
            if case=='real':z+=f'正式得分 {get("real128_ablation.json")["retest22/real-base"]["score"]:.2f}。'
            record('逐层复验',tag+'，第二批原量化','给第二批单独建立对照','第二批校准，沿用原 128 张，保持 W4A4',z,'只和第二批相同图片的恢复版比较。','retest22/'+case+'-base/rows.jsonl')
        for j in ([0,6,13,20,27,35] if draw==1 else [0,35,27]):
            p=group+'/'+case+'-L'+str(j)
            a=rows(case+'_runs/mas' if draw==1 else 'retest22/'+case+'-base')
            b=rows(p)
            assert len(a)==len(b)==64 and all(x['inputs']==y['inputs'] for x,y in zip(a,b))
            pc,ic=paircount(a);p2,i2=paircount(b)
            s=f'两图全对 {pc} 到 {p2} 对，单图 {ic} 到 {i2} 张。'
            src=[p+'/rows.jsonl']
            verdict='单层临时改用高精度，不能计作纯 W4A4 改善。'
            if case=='real':
                if j==27:r=get('confirm27_status.json')['complete']['real-'+('mas' if draw==1 else 'mas2')];src.append('confirm27_status.json')
                else:r=get('real128_ablation.json')[p];src.append('real128_ablation.json')
                y=r.get('after',r.get('score'))
                s+=f'TextVQA 从 {r["before"]:.2f} 到 {y:.2f} 分，变化 {r["delta"]:+.2f} 分。'
                if j==27:verdict='换校准数据后提分方向反转。'
            else:s+=f'变背景后改口 {sum(x["flip"] for x in a)} 到 {sum(x["flip"] for x in b)} 对。'
            record('逐层复验',f'{tag}，第 {draw} 批恢复第 {j} 层','定位量化敏感层' if draw==1 else '换校准样本，看同一层的效果能否重复','64 对图片，临时把指定层换回 BF16',s,verdict,*src)
for arm in ('mas','mas2'):
    z=get('confirm27_status.json')['complete']['real_next-'+arm]
    for idx,k in enumerate(('base','L27')):
        p='confirm27/'+arm+'-'+k
        a=rows(p);pc,ic=paircount(a)
        assert len(a)==128 and pc==z['pairs'][idx] and ic==z['strict_images'][idx]
        r=f'TextVQA {z[["before","after"][idx]]:.2f} 分。两图全对 {pc}/128 对，单图答对 {ic}/256。'
        if idx:r+=f'相对同批变化 {z["delta"]:+.2f} 分，升分 {z["up"]} 题、降分 {z["down"]} 题。'
        record('第 27 层换图',names[arm]+('，恢复第 27 层' if idx else '，原量化'),'检验挑出第 27 层后换图片还能否提分','另 256 张真实图，原开发组的题与图均排除',r,'两批结果仍一降一升，停止固定选第 27 层。' if idx else '保留此次同图基线，不能沿用原 128 张分数。',p+'/rows.jsonl','confirm27_status.json')
for arm in ('bf','mas','splitbf','split'):
    p='diverge22/'+arm+'/done.json'
    v=get(p)
    record('生成回放','变化回答回放，'+names[arm],'定位两边第一次选词不同的位置','只回放两模型答案有变化的图片',f'{v["n"]} 条中有 {v["identical"]} 条复现原回答。','只能解释有变化的题，不能推出全体错误比例。',p,'next_status.json')
record('生成回放','可见文字与实际前文','排除大小写改变造成的误判','MASQuant 第一批，真实图新增错 13 张','5 张保留浮点答案后多写。其中只有 1 张生成前文完全相同，另 4 张有大小写等差异。','仅靠字符串包含不能断言错误发生在停止位置。','stop_check.json')
record('运行修复','校准样本查重','避免把已有图片误当新图片','预备的 256 条缓存','全部与前两批校准图片重叠。另取清单第 256 至 287 项，共 32 张，每类问题 8 张。','这 32 张用于无标签诊断，未核验与 SplitQ 训练集的关系。','pilot32/dev.json','prefix_inputs.py','prepare_pilot.sh')
record('运行修复','固定前文任务首次失败','验证输入路径','第一、二批 MASQuant 各 1 组','模型加载后改变运行目录，最初两组没读到清单。改用绝对路径后全部重跑成功。','首次失败不计作模型得分。','prefix_body.txt','prefix_probe.py')
prefix=get('prefix_status.json');cached=get('cached_status.json')
for mode in ['prefix22','cached22']:
    counts=prefix if mode=='prefix22' else cached
    assert not counts['failed'] and set(counts['completed'])==set(names)
    for arm in names:
        label='整段复算' if mode=='prefix22' else '逐步复算'
        path=mode+'/'+arm
        assert get(path+'/done.json')['n']==288
        if arm in ['bf','splitbf']:
            r='核对 288 张图的浮点前文和结束位置，作为对应量化版本的参照。'
            if mode=='cached22':
                lines=[json.loads(s) for s in P(path+'/positions.jsonl').read_text().splitlines()]
                count=sum(all(y['picked']==x for x,y in zip(t['ids'],t['steps'])) for t in lines)
                r=f'{count}/288 张逐步选择与原浮点生成记录完全一致。'
            v='两套运行环境各用自己的浮点参照。'
        else:
            data=counts['results' if mode=='prefix22' else 'cases'][arm]
            seq=['pilot32','small','real']
            if mode=='prefix22':
                ends=[data[k]['all']['positions']['end']['continues']['count'] for k in seq]
                v='整段复算与自由生成可能不同，需逐步复算。'
            else:
                ends=[data[k]['all'].get('end_continues_at_end',0) for k in seq]
                z=data['real']['down'];v=f'真实图 {z["samples"]} 道实际降分题中，有 {z.get("end_continues_at_end",0)} 道在给定浮点前文时倾向续写。'
            r='在浮点答案结束处仍选择继续写，COCO %d/32、数字图 %d/128、真实图 %d/128。'%tuple(ends)
        record('同一前文',label+'，'+names[arm],'检查终止、提前停和换词。保留回答不变的样本','32 张预试图、128 张小图、128 张照片。浮点前文固定',r,v,path+'/positions.jsonl','prefix_status.json' if mode=='prefix22' else 'cached_status.json')
for k in ('mas','split'):
    for c,tag in [('real','真实图'),('small','低分辨率图')]:
        x=get('verify_prefix_replay.json')['results'][k][c]['all'];y=cached['audit'][k][c]['all']
        assert x['n']==y['n']
        record('生成方法核验',names[k]+'，'+tag,'判断哪种复算方法更符合实际生成','只取已有逐步回放且自由回答不同的题目',f'在第一次选择不同的位置，整段复算同时还原双方选择 {x["both_exact"]}/{x["n"]}，逐步复算 {y["both_exact"]}/{y["n"]}。','验证的是测量方法。没有更换量化参数或获得新的问答分数。','cached_status.json','verify_prefix_replay.json')
with (base/'recent.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow('阶段,实验,目的,条件与样本,结果,判断,依据'.split(','));w.writerows(ledger)
print('recent',len(ledger),Counter(x[0] for x in ledger))

