"""Render a human-readable snapshot from complete reports only."""
from review_next import json,P,os,sys,time,load
def text():
    state=load('layer_review.json')
    shifts=load('direction_review.json')
    first=load('next_status.json')
    rep=load('retest_status.json')
    follow=load('prefix_status.json')
    lines=['# 首尾层与生成过程实验','',
           '仅汇总已完成且通过输入核对的组。真实图分数使用 TextVQA 评分规则，样本是 128 张历史诊断图。低分辨率使用 128 张数字图，要求数字完全相同。每对两张都答对才计为通过。各层单独恢复为 BF16，其他层维持量化。','',
           '第一批真实图恢复完成 '+str(sum(n.startswith('real-L') for n in first['finished']))+'/6 组。第二批复验完成 '+str(len(rep['finished']))+'/6 组。同一前文对照完成 '+str(len(follow['completed']))+'/5 组。','']
    fail=first['failed']+rep['failed']+follow['failed']
    if fail:lines.extend(['需要检查的任务包括 '+', '.join(fail)+'。',''])
    for case,desc in [('real','真实图'),('small','低分辨率')]:
        lines.extend(['## '+desc,'','| 校准批次 | 恢复层 | 正确图片 /128 | 通过图片对 /64 | TextVQA 分数 | 升分 / 降分题数 |','|---|---|---|---|---|---|'])
        c=0
        for draw in ('1','2'):
            d=state['results'][case+draw]
            for k in sorted(d,key=lambda s:int(s[1:])):
                r=d[k];m=r.get('textvqa')
                def change(t):return str(r[t]['before'])+' → '+str(r[t]['after'])
                score=('{:.2f} → {:.2f}'.format(m['before'],m['score']) if m else ('待评分' if case=='real' else '—'))
                wins=(str(m['improved'])+' / '+str(m['worse'])) if m else '—'
                lines.append('| '+' | '.join([draw,k[1:],change('images'),change('pairs'),score,wins])+' |')
                c+=1
        if not c:lines.append('| 待完成 | — | — | — | — | — |')
        lines.append('')
    lines.extend(['## 答案缩短时的得失','','只有新回答完整保留了旧回答的开头、后面内容被省略时才归入这一类。比较时统一大小写与空格。分数变化按 128 题总分折算，包含部分得分。','',
      '| 批次和层号 | 缩短题数 | 升分 | 降分 | 同分 | 缩短题净贡献 | 全部题目净变化 |','|---|---:|---:|---:|---:|---:|---:|'])
    for name,r in sorted(shifts.items()):
        a=r['counts'].get('shorter_prefix',dict(n=0,up=0,down=0,tied=0,points=0))
        title=('第二批 ' if name.startswith('retest') else '第一批 ')+name.split('-L')[-1]
        lines.append('| '+' | '.join([title]+[str(a[k]) for k in ('n','up','down','tied')]+['{:+.2f}'.format(a['points']),'{:+.2f}'.format(r['net'])])+' |')
    if state['repeat']:
        lines+=['','## 换校准数据后能否救回同一张图','']
        for k,v in state['repeat'].items():
            a=v['images']
            lines.append('- '+k.replace('realL','真实图第 ').replace('smallL','低分辨率第 ')+' 层。两次原模型都答错 '+str(a['wrong_in_both'])+' 张，两批都救回 '+str(len(a['fixed_both']))+' 张，两批都新错 '+str(len(a['lost_both']))+' 张。')
    if follow['results']:
        lines+=['','## 相同前文下的停止和选词','','整段复算只衡量给定前文时的倾向。第一列比较浮点模型自然结束的位置。第二列是在排除结束选项后比较开头的候选词元，统一可见文字的大小写。两项可能重叠，不能作为实际答错题数。','',
            '| 模型与样本 | 应停时继续 / 可比较位置 | 排除结束后的开头候选变化 / 可比较位置 |','|---|---:|---:|']
        for arm,cases in follow['results'].items():
            for case,m in cases.items():
                s=m['all']['positions']
                def frac(x):return str(x['count'])+' / '+str(x['n'])
                lines.append('| '+arm+' '+case+' | '+frac(s['end']['continues'])+' | '+frac(s['start']['changed_word_after_casefold'])+' |')
    return chr(10).join(lines)+chr(10)
if __name__=='__main__':
    for _ in range(720):
        name=P('layer-progress.md')
        tmp=P('layer-progress-'+str(os.getpid())+'.tmp')
        tmp.write_text(text(),encoding='utf8')
        tmp.replace(name)
        if '--watch' not in sys.argv or P('STOP').exists():break
        if load('layer_review.json')['ready']==16 and len(load('direction_review.json'))==8 and len(load('prefix_status.json')['results'])==3:break
        time.sleep(45)
