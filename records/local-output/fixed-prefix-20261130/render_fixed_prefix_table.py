import json
from pathlib import Path
r=Path('results')
data=json.loads((r/'fixed-prefix-summary-20261130.json').read_text())
labels={'bf16':'BF16','a4':'原W4A4','noact':'关闭激活量化'}
lines=['2026-11-30 TextVQA固定前缀逐题对照','每行依次记录题号、模型、缓存、自由生成首次分歧、重复开始、自由生成结束符、固定前缀首次内容分歧、参考答案末尾EOS排名、缓存切换首次分歧。位置从1开始。','—表示未观测到分歧或重复。结束符按生成包装器传入的实际EOS 151645统计。','']
def fmt(x):
    return '—' if x is None else str(x)
for doc_id in sorted({x['doc_id'] for x in data['rows']}):
    group=[x for x in data['rows'] if x['doc_id']==doc_id]
    lines.extend([f"题 {doc_id}  {group[0]['question']}",'标注：'+', '.join(group[0]['annotated_answers'])])
    for x in group:
        fields=[doc_id,labels[x['model']],x['cache'],x['free_first_diff_vs_bf16'],x['free_repeat_start'],x['free_final_eos'],x['fixed_first_content_diff'],x['fixed_eos_rank'],x['fixed_first_cache_diff']]
        lines.append(' | '.join(map(fmt,fields)))
        lines.append('  输出 '+x['prediction'].replace('\n',' / '))
    lines.append('')
(r/'fixed-prefix-per-question-20261130.txt').write_text('\n'.join(lines),encoding='utf-8')
