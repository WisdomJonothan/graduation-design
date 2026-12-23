"""Refresh the comparison table while confirmation and cached jobs run."""
from review_next import P,load,time,sys,os
def render():
    conf=load('confirm27_status.json')
    c=load('cached_status.json') if P('cached_status.json').exists() else {'completed':[],'cases':{},'audit':{},'failed':[]}
    before=load('verify_prefix_replay.json')['results']
    pairs=conf['complete']
    out=['# 第 27 层复验与逐步生成核对','',
      '每次只恢复第 27 层的高精度，分别与同一批参数、同一批图片的 W4A4 结果比较。两次校准使用不同的 128 条样本。原图为首次挑选层时的图片，换图采用同一题库中另外 256 张照片。','',
      '| 真实照片 | 校准 | 原量化分数 | 恢复后 | 变化 | 升分题数 | 降分题数 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for task,label in [('real','原图 128 张'),('real_next','换图 256 张')]:
        for k,num in [('mas',1),('mas2',2)]:
            key=task+'-'+k
            rec=pairs.get(key)
            if rec:
                out.append('| '+label+' | '+str(num)+' | {before:.2f} | {after:.2f} | {delta:+.2f} | {up} | {down} |'.format(**rec))
            else:
                out.append('| '+label+' | '+str(num)+' | '+('需检查' if key in conf['failed'] else '待完成')+' | — | — | — | — |')
    out+=['','以上分差先按原始精度计算，再四舍五入。分数使用 TextVQA 评分程序。低分辨率数字图单独按 64 对图片计数。','']
    for k,num in [('mas',1),('mas2',2)]:
        rec=pairs.get('small-'+k)
        if rec:out.append('- 第 '+str(num)+' 批校准参数下，通过组数从 '+str(rec['pairs'][0])+' 变为 '+str(rec['pairs'][1])+'。')
    out+=['','## 逐步生成核对','',
      '比较自由回答发生变化的图片。在两模型首个选择不同的位置，检查复算能否同时还原双方原来选中的词。分母只含有原答回放的数据。第二批 MASQuant 没有这份逐题回放。','',
      '| 模型 | 样本 | 整段复算还原 | 逐步复算还原 |','|---|---|---:|---:|']
    def fmt(x):return str(x['both_exact'])+' / '+str(x['n'])
    for a,label in [('mas','MASQuant 第一批'),('split','SplitQ')]:
        for case,name in [('real','真实图'),('small','低分辨率')]:
            u=before[a][case]['all'];r=c['audit'].get(a)
            out.append('| '+label+' | '+name+' | '+fmt(u)+' | '+(fmt(r[case]['all']) if r else '待完成')+' |')
    out+=['','逐步复算已完成 '+str(len(c['completed']))+'/5 组。每组 288 张，包含答对、答错和回答没有变化的图片。逐步复算固定浮点前文，统计每步在固定选择之前模型自己的第一选择。首个分歧之后，两模型在实际自由回答时可能使用不同前文。']
    if c['failed'] or conf['failed']:out.extend(['','需检查的任务为 '+', '.join(c['failed']+conf['failed'])+'。'])
    tmp=P('confirm27-progress-'+str(os.getpid())+'.tmp')
    tmp.write_text(chr(10).join(out)+chr(10),encoding='utf8')
    tmp.replace('confirm27-progress.md')
    return bool(conf['pending']) or len(c['completed'])+len(c['failed'])<5
if __name__=='__main__':
    for _ in range(700):
        if not render() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(40)
