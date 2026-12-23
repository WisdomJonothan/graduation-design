"""Collect archived scores and build the linked retrospective. No inference or change to source scores."""
from pathlib import Path
from urllib.parse import quote
from collections import Counter
import re,csv,json,sys,os
here=Path(__file__).resolve().parent
root=here.parents[1]
def load(p):
    return json.loads((root/p).read_text(encoding='utf-8-sig'))
def clean(t):
    return re.sub(r'\s+',' ',t.strip().replace('；','。').replace(';','。').replace('：','，').replace('，。','。'))
def raw(p):
    return list(csv.reader((here/p).open(encoding='utf-8-sig')))[1:]
def domark(s):return s.replace('|','&#124;').replace('<','&lt;')
def pathlink(p):
    return quote(os.path.relpath(p,root/'docs').replace('\\','/'),safe='/.-_')
def classify(j,i):
    if j==0:
        if i==28:return '中途停止'
        if i in [1,2,3,4,5,6,9,13,155,164,165,166]:return '流程与排错'
        if i in [14,20,26,156]:return '校准与构建'
        if i in [7,8,10,11,12,15,16,17,18,19,21,22,24,25,27,67,68,70,79,80,83,86,*range(87,95),112,114,*range(124,132),146,147,150,151]:return '全量评测'
        if i in [23,69,81,82,95,97,111,113,116,117,122,148,149,152,153]:return '复算与核查'
        if i in [85,96,115,132,134]:return '抽样评测'
    if j==1:
        if i in [3,4,5,6,34,35,36,39,46,65,90,96,97]:return '校准与核验'
        if i in [18,19,20,21]:return '全量评测'
        if i in [22,67,91,92,122]:return '补测与排查'
        if i in [44,45,47,48,49,53,54,55,56,57,58,59]:return '分片或缺题'
        if i in [26,27,60,66,68,69,70,71,72,93,94,*range(123,130)]:return '抽样评测'
        if i in [23,24,25,28,29,30,31,32,33,50,51,52,61,62,63,64,*range(73,90),95,*range(115,122)]:return '复算与核查'
    if j==2:
        if i in [45]:return '补测与排查'
        if i in [46,48,66,73]:return '全量评测'
        if i in [4,5,31,34,38,41,44,47,49,50,65,71,72]:return '抽样评测'
        if i in [3,6,7,8,32,39,42,43,*range(51,65),67,68,69,70,*range(74,77)]:return '复算与核查'
    if j==3:
        if i in [1,2,16,56,57]:return '流程与排错'
        if 17<=i<=26 or i>=51:return '复算与核查'
        if 27<=i<=50:return '逐层对照'
    return '小样本诊断'

titles=['早期复现与故障定位','校准与损失对照','六组复验与答案选择','图片与逐层复验']
periods=['起步至12月3日','12月4至13日','12月14至22日','12月22日']
m=['# 实验逐项清单','', '[先读项目复盘](35-project-review.md) · 截至 2026 年 12 月 22 日已回收的记录。','',
   '同一次实验可产生多个任务成绩和复算结果。按研究问题、对照设置和任务列项，部分参数扫描合并记录。编号用于检索，不代表训练次数。表内 OCRBench 若写“题”表示答对数量，写“分”采用百分制。','',
   '依据链接指向本地归档。部分早期原始文件在仓库上一级的实验目录中。缺少这些文件的读者可先读对应的项目说明。','']
ledger=[];missing=[];stats=[];uniq=set();outside=set()
for j,fn in enumerate(['early','mid','late','recent']):
    if not (here/(fn+'.csv')).exists() and '--trial' in sys.argv:continue
    rows=raw(fn+'.csv')
    stats.append([titles[j],len(rows)])
    m.extend(['## '+titles[j],'',f'{periods[j]}，共 {len(rows)} 条。',''])
    stageprev=None
    for idx,row in enumerate(rows,1):
        assert len(row)==7 and all(x.strip() for x in row),row
        stage,name,why,setup,result,comment=map(clean,row[:-1])
        stage=re.sub(r'^\d{2}\s+','',stage)
        date=periods[j]
        if ' · ' in stage and '月' in stage.split(' · ')[0]:
            date,stage=stage.split(' · ',1)
        if stage!=stageprev:
            m.extend(['### '+stage,'','| 编号 | 实验与目的 | 条件与样本 | 结果 | 判断与依据 |','|---|---|---|---|---|'])
            stageprev=stage
        links=[];labels=[]
        for i,src in enumerate(re.split(r'\s*\|\s*',row[-1])):
            path=(root/src).resolve()
            if not path.exists():missing.append((fn,name,src))
            if not path.is_relative_to(root):outside.add(path)
            uniq.add(path)
            link=pathlink(path)
            links.append(f'[记录{i+1}]({link})')
            if path.parent.name=='docs':labels.append('说明 '+path.name[:2])
            elif path.name in ['done.json','rows.jsonl','positions.jsonl','results.json','summary.json','metrics.json']:labels.append(path.parent.name+'/'+path.name)
            else:labels.append(path.name)
        code='ABCD'[j]+f'{idx:03d}'
        kind=classify(j,idx)
        if len(labels)>1:labels=[labels[0],f'另有 {len(labels)-1} 份依据']
        ledger.append([code,kind,date,stage,name,why,setup,result,comment,'\n'.join(labels)])
        m.append('| '+' | '.join([code+'<br>'+kind,'**'+domark(name)+'**<br>'+domark(why),domark(setup),domark(result),domark(comment)+'<br>'+' · '.join(links)])+' |')
        if idx<len(rows) and re.sub(r'^\d{2}\s+','',rows[idx][0]).split(' · ')[-1]!=stage:m.append('')
    m.append('')
print(stats, 'sources',len(uniq),'outside repo',len(outside),'missing',len(missing),missing[:6])
print('ledger',len(ledger),'duplicates',len(ledger)-len(set(tuple(x[1:]) for x in ledger)))
if '--trial' not in sys.argv:
    assert not missing
    (root/'docs/36-experiment-ledger.md').write_text('\n'.join(m)+'\n',encoding='utf-8')

config=load('results/scoreboard.json')['full_3b']
notes=['服务器 FP16 出现数值溢出','服务器稳定浮点参照','公开实现，视觉损失系数 0.5','只改系数，不能视作作者原设置','公开实现，单独校准','用 A8 参数，CMC 约 1.03 GB','用 A8 参数，CMC 约 0.26 GB','A8 参数，按低预算分配','A8 参数，同类投影内随机打乱','A8 参数，按奇异值分配','原生校准 256 条、15 轮','共用上一行参数，保留浮点因子','A4 分组校准，高预算','A4 分组校准，低预算','高预算，均值损失对照组','低预算，均值损失对照组','早期单组，OCRBench 少 1 题','OCRBench 少 14 题','只记已完成的任务','第二批早期结果，后续重新校准','第二批早期结果，后续重新校准']
big=[]
assert len(notes)==len(config)
for i,x in enumerate(config):
    name=x['configuration'].replace('同上，低秩.05','A4 分组校准，文本插值 α=0.25，CMC 0.05').replace('损耗','损失')
    big.append([i+1,name,x.get('textvqa'),x.get('textvqa_questions'),x.get('ocrbench'),x.get('ocrbench_questions'),notes[i],'成绩归档'])
big.extend([[22,'原始 W4A4，未分组',0,1200,0.1,1000,'TextVQA 提前停止，OCRBench 答对 1 题','A027–028'],[23,'A8 参数，W4A4 连续分组，每组 64 通道',47.838,5000,63.2,1000,'与第 6 项比较分组方式','A087–088'],[24,'A8 参数，W4A4 只按文字排序，每组 64 通道',60.508,5000,65.0,1000,'与第 6 项比较分组方式','A091–092']])
big.extend([[25,'A8 参数，W4A4 共享排序，组宽 64',56.634,5000,61.0,1000,'共用一套排序','A089–090'],[26,'3B 旋转 W4A4',47.030,5000,46.5,1000,'单独的旋转对照','A079–080'],[27,'W4A8 调整停止标记',65.722,5000,None,None,'已改变解码设置','A068'],[28,'W4A6 调整停止标记',57.838,5000,62.0,1000,'已改变解码设置','A067、070'],[29,'W4A8 直接取整',None,None,0.3,1000,'OCRBench','A015'],[30,'W4A8 SmoothQuant',None,None,72.7,1000,'OCRBench','A016'],[31,'W4A8 关闭补偿',None,None,42.8,1000,'OCRBench','A017'],[32,'W4A4 缩放值减半，按汇总误差分配',54.184,5000,60.7,1000,'每个位置 6552 个缩放值','A112、114'],[33,'W4A4 缩放值减半，图文等权',54.810,5000,62.4,1000,'每个位置 6552 个缩放值','A112、114']])
dr='research/dec14-followup/'
pairs=load(dr+'experiment-2-six-pair-progress.json')['pairs']
rr=load('research/dec22-evidence/review32.json')
dr+='short-dec16/'
cross=load(dr+'select21.json')['groups']
base=load(dr+'compare18.json')['groups']
multi=[]
for key,title,n,unit in [('text','TextVQA',1000,1),('doc','DocVQA',226,1),('ocr','OCRBench',1000,10)]:
    for k,(a,b,c) in sorted(rr[key]['groups'].items()):
        s=pairs[k]['scores'] if key=='text' else {}
        if key=='text':
            t=base[k].copy();t['scale']=t['dynamic']
            assert abs(a-s['author'])<0.00001
        elif k in cross[key]:t=cross[key][k]
        else:
            assert k=='draw1-seed3' and key=='ocr'
            t={u:z['score'] for u,z in load(dr+'cross18.json')['ocrbench'].items()}
        assert abs(a-t['base'])<.00001 and abs(b-t['both'])<.00001
        multi.append([title,n,f'第{k[4]}批 · 种子{k[-1]}',a/unit,s.get('mean'),s.get('bt25'),t['scale']/unit,t['rank']/unit,b/unit,c/unit])
assert len(multi)==16
for begin,stop in [(0,6),(6,12),(12,16)]:
    a=multi[begin:stop]
    print(a[0][0],[(round(sum(x[y] for x in a)/len(a),6),sum(x[y]>x[3] for x in a)) for y in (3,6,7,8,9)])
layer=load('research/dec22-evidence/confirm27_status.json')['complete']
lay=[[layer[k][z] for z in ['before','after']] for k in ['real-mas','real-mas2','real_next-mas','real_next-mas2']]
dest=Path(sys.argv[1])
dest.write_text(json.dumps(dict(ledger=ledger,multi=multi,big=big,lay=lay,stats=stats),ensure_ascii=False),encoding='utf-8')

