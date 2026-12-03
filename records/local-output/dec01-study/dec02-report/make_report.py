"""Generate the dated Chinese supervisor brief from the paired evaluation records."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

base = Path(__file__).resolve().parent
paper = base.parents[1] / "pdf" / "MASQuant阶段汇报_2026-12-02.pdf"
paper.parent.mkdir(exist_ok=True)
holdout = json.loads((base / "holdout.json").read_text(encoding="utf-8"))["scores"]
ocr = json.loads((base / "ocr.json").read_text(encoding="utf-8"))["overall"]
eqfile = base / "eqtext.json"
eqtext = json.loads(eqfile.read_text(encoding="utf-8")) if eqfile.exists() else None
fullfile = base / "fulltext.json"
full = json.loads(fullfile.read_text(encoding="utf-8")) if fullfile.exists() else None
for font, file in [("cn", "msyh.ttc"), ("cn-bold", "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(font, str(Path("C:/Windows/Fonts") / file)))
ink, teal, muted = "#162D3B", "#07685D", "#4F6270"
story = []


def text(value, size=10.2, lead=17.5, bold=False, color=ink, after=7):
    style = ParagraphStyle("body", fontName="cn-bold" if bold else "cn",
        fontSize=size, leading=lead, wordWrap="CJK", textColor=colors.HexColor(color), spaceAfter=after)
    story.append(Paragraph(value, style))


def title(value):
    text(value, 22, 30, True, after=10)


def heading(value):
    story.append(Spacer(1, 6))
    text(value, 13, 19, True, teal, 5)


def table(data, widths):
    obj = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    obj.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "cn"), ("FONTNAME", (0, 0), (-1, 0), "cn-bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("LEADING", (0, 0), (-1, -1), 14),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6F0EE")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(ink)),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 1), (-1, -1), .35, colors.HexColor("#D5DFDF"))]))
    story.extend([obj, Spacer(1, 8)])


title("MASQuant 复现进度与 W4A4 改进")
text("导师交流稿　｜　Qwen2.5-VL-3B-Instruct　｜　2026 年 12 月 2 日", 10, 16, color=muted)
text("保留逐词元量化的 W4A4 改进在完整 OCRBench 得到 46.50 分，原版为 0.10 分。改进方案在完整 TextVQA 得到 47.03 分。在原版得零分的同一批 1,200 道题上，改进后有 631 题拿到正分。", 13, 22, True)
heading("论文复现到哪一步")
table([["3B 配置", "OCRBench\n论文", "OCRBench\n本次复现¹", "TextVQA\n论文", "TextVQA\n本次复现¹"],
       ["原始 FP16", "79.3", "77.6", "77.9", "75.796"],
       ["原始 BF16", "—", "78.9", "—", "77.788"],
       ["MASQuant W4A8", "67.2", "72.0", "69.2", "53.834"],
       ["MASQuant W4A6", "66.7", "62.9", "65.3", "47.672"],
       ["MASQuant W4A4", "—", "0.1", "—", "0（前 1200）"]], [135, 82, 87, 82, 100])
text("¹ 复现实验运行于 RTX 3090 服务器。OCRBench 全部 1,000 题，TextVQA 验证集全部 5,000 题，原版 W4A4 按约定在 1,200 题停止。论文表 1 未列 3B 的 W4A4 任务分数。TextVQA 按标注者答案共识给分，一题可得部分分。", 9, 15, color=muted)
heading("我们实际运行的配置")
text("作者公开代码固定至 3d32ae4。MAS 平滑参数用 128 条图文样本校准，2 轮、batch 1、seed 2、学习率 0.05。代码中图像损失权重为 0.5，文字为 1。随后按各自参数构建白化矩阵和低秩视觉补偿 CMC。")
text("36 个解码块共 252 个线性投影量化，权重按输出通道，激活按词元动态取范围。视觉编码器和输出头沿用浮点路径。216 个投影带 CMC，秩比例 0.2，实际秩为 409 或 51，运行时 BF16 因子约占 0.957 GiB。分数来自模拟量化推理。")
heading("与论文差距的一个线索")
eq_sentence = f"TextVQA 全量由 53.834 变为 {eqtext['equal_score']:.3f}。" if eqtext else "TextVQA 等权对照正在跑全量。"
text("W4A8 将图像损失权重从 0.5 单独改为 1，重新校准并构建 CMC。OCRBench 从 72.0 变为 72.2。" + eq_sentence + " FP16 的 TextVQA 有 141 题触发数值异常，已按零分计入全量分母。")
story.append(PageBreak())
title("W4A4 在哪里恢复了")
heading("保留逐词元量化的方案")
text("从作者的 A4 平滑参数出发，将每个有效向量内尺度绝对值的最大最小比限制到 7；对平滑后的激活与相应权重施加一致的 128 通道块 Hadamard 旋转，再按原秩预算重建 CMC。推理沿用原始贪心解码与 128 个新词元上限。额外算力主要来自运行时旋转。".replace("；","，"))
table([["评测", "原版 W4A4", "改进 W4A4", "BF16"],
       ["OCRBench 全部 1000 题", f"{ocr['native']:.1f}", f"{ocr['strict']:.1f}", f"{ocr['bf16']:.1f}"],
       ["TextVQA 原同题前 1200", "0", "48.29", "—"],
       ["TextVQA 独立 128 张图", "0", "38.75", "76.09"]] +
      ([["TextVQA 全部 5000 题", "—", f"{full['strict']:.3f}", "77.788"]] if full else []), [215, 92, 102, 77])
text("独立 128 图每图一题。原版全部触及长度上限，改进后 55 题获得正分，全部在上限内结束。配对增益 +38.75 分，按图重采样的 95% 区间为 +30.70 至 +46.80。完整 5,000 题有 15 题触及上限，零运行异常。只限制尺度而省去旋转，在 32 道开发题上仍为 0 分。")
heading("固定每组 64 通道，判断通道排序的作用")
methods = [("逐词元，每个投影一个尺度","calA8-per-token"), ("64 通道连续分组","calA8-group64"),
           ("按共同的图文通道排序分组","calA8-shared"), ("图像、文字按各自排序分组","calA8-modal")]
table([["同一批 128 张图", "TextVQA 分数", "得正分题数", "触及长度上限"]] +
      [[name, f"{holdout[k]['points']:.2f}", str(holdout[k]["positive"]), str(holdout[k]["at_128_token_limit"])] for name,k in methods],
      [202, 100, 85, 99])
text("这四组均用原 W4A8 校准得到的平滑参数与 CMC，推理权重和激活均为 4 bit。每词元的激活尺度总数从 252 增至 13,104；三种分组法彼此使用相同数量的尺度。单套和双套排列在当前实现中另占约 12.8 和 25.6 MiB。".replace("；","。"))
text("模态排序比连续分组高 12.42 分（95% 区间 +4.61 至 +20.16），比共享排序高 4.77 分（−1.80 至 +11.41）。将文字排序同时用于图像和文字，得 60.86 分。模态排序高出 3.52 分，区间为 −3.05 至 +10.00。", 9.7, 16)
story.append(PageBreak())
title("论文还要回答的三个问题")
heading("一　哪些视觉任务仍然困难？")
table([["OCRBench 题型", "样本", "改进 W4A4", "BF16"],
       ["艺术字识别", "50", "86.0", "90.0"], ["自然场景文字问答", "200", "63.5", "85.5"],
       ["文档问答", "200", "30.5", "75.5"], ["关键信息提取", "200", "38.0", "88.5"],
       ["手写数学公式", "100", "5.0", "31.0"]], [213, 65, 114, 94])
text("文档问答和关键信息提取与 BF16 仍相差 45.0 和 50.5 分。下一份跨任务检验使用 ScienceQA 的 4,241 道题，将含图题和纯文字题分别统计。")
heading("二　收益来自量化粒度、旋转，还是模态信息？")
text("16 条校准样本的前四层重放显示，从共享排序换成模态排序，文字词元的投影相对平方误差中位数从 0.93% 降到 0.73%，图像词元从 0.93% 升到 1.03%。两种模态的变化方向不同。下一项对照固定分组大小，将 A8 校准参数及配套 CMC 换成 A4 校准版本。")
heading("三　结果能否支撑投稿？")
text("逐词元改进在已登记的开发与复验图之外的 2,114 张图、3,324 道题上得 47.27 分，与全量 47.03 分接近。160 道重复运行题的输入、逐词元输出及分数全部复核一致。接下来比较分组方案的全量收益，在 7B 上重新校准，并记录额外显存和运行时间。")
text("RPTQ 已研究通道重排后分组量化，SplitQ 已在视觉语言模型上研究 W4A4。投稿时需要在相同模型、任务、生成规则下与这些方法或其适用对照比较，并说明校准预算、浮点分支与额外计算的差异。")
heading("结果出处")
text("原论文 Hu 等《MASQuant》，表 1（任务准确率）、表 4（损失权重）及表 7（7B 的 RTX 4090 预填充速度）。本次报告的 OCRBench 与 TextVQA 均为任务分数。", 9.3, 15)
text('<link href="https://arxiv.org/abs/2304.01089" color="#07685D">RPTQ 原文 · arXiv:2304.01089</link>　　 <link href="https://arxiv.org/abs/2605.19929" color="#07685D">SplitQ 原文 · arXiv:2605.19929</link>',9,15)


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#D5DFDF"))
    canvas.line(48, 42, 547, 42)
    canvas.setFont("cn", 8)
    canvas.setFillColor(colors.HexColor(muted))
    canvas.drawString(48, 27, "MASQuant 复现与 4 bit 激活量化研究")
    canvas.drawRightString(547, 27, str(doc.page))


doc = SimpleDocTemplate(str(paper), pagesize=(595.3,841.9), leftMargin=47,rightMargin=47,
                        topMargin=39,bottomMargin=51, title="MASQuant 复现与 W4A4 改进")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(paper)
