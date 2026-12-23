"""Render an advisor briefing from completed and checked A/B trials."""
from pathlib import Path as P
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor as C
from pypdf import PdfReader
import json,sys
base=P(__file__).resolve().parent
repo=base.parents[2]
dst=repo/'output'/'pdf'/'MASQuant研究线索与导师汇报.pdf'
dst.parent.mkdir(exist_ok=True,parents=True)
def load(p):return json.loads((base/p).read_text(encoding='utf-8-sig'))
a=load('ab_report.json')['complete']
t=load('trace_report.json')['foils']['mas']
small=a['ab-small-mas']
assert small['comparison']['free_bad']['both']==8 and small['images']['both']==124
assert t['real']['original']==10 and t['real']['error']==5 and t['small']['error']==7
for f,n in [('cn','msyh.ttc'),('bold','msyhbd.ttc'),('arial','arial.ttf'),('ab','arialbd.ttf')]:
 pm.registerFont(TTFont(f,'C:/Windows/Fonts/'+n,subfontIndex=0))
w,h=A4;L=42;R=w-L;W=R-L
navy='#12334A';teal='#006F6A';soft='#E5F4F1';ink='#17394B';sub='#4B6370';light='#EDF3F5';grid='#C5D5DA';ochre='#A4441B';redbg='#FCEFE4';white='#FFFFFF'
c=Canvas(str(dst),pagesize=A4,pageCompression=1)
c.setTitle('从 MASQuant 复现到 W4A4 自由回答误差分析')
c.setAuthor('Qwen2.5-VL 量化研究')
def txt(x,y,s,z=11,font='cn',color=ink,anchor='l',maxw=None):
 s=str(s);width=pm.stringWidth(s,font,z)
 if maxw and width>maxw:raise ValueError((s,round(width,2),maxw))
 left=x-(width if anchor=='r' else width/2 if anchor=='c' else 0)
 if left<18 or left+width>w-18:raise ValueError((s,left,width))
 c.setFillColor(C(color));c.setFont(font,z);c.drawString(left,h-y,s)
def rect(x,y,width,height,color):
 c.setFillColor(C(color));c.rect(x,h-y-height,width,height,stroke=0,fill=1)
def line(x,y,x2,y2,col=grid,z=.7):
 c.setStrokeColor(C(col));c.setLineWidth(z);c.line(x,h-y,x2,h-y2)
def paragraph(x,y,s,width=W,z=11,lead=19,color=ink,font='cn'):
 import re
 words=re.findall(r'[A-Za-z0-9][A-Za-z0-9.\-:/%]*|.',s)
 rows=[];buf=''
 for b in words:
  if b in '。，、。；！？（）」”》' and b!='（' and len(buf)>0:
   buf+=b;continue
  if pm.stringWidth(buf+b,font,z)>width-8:rows.append(buf.rstrip());buf=b.lstrip()
  else:buf+=b
 if buf:rows.append(buf)
 for j,s1 in enumerate(rows):txt(x,y+j*lead,s1,z,font,color)
 return y+(len(rows)-1)*lead
def start(i,part,title,lead):
 rect(L,32,26,3,teal)
 txt(L,55,'MASQuant    /    Qwen2.5-VL-3B',10,'ab',teal)
 txt(R,55,part+'     /     2026.12.23',9.5,'cn',sub,'r')
 line(L,66,R,66);txt(L,105,title,23,'bold',navy,maxw=W)
 assert paragraph(L,132,lead,W,11.6,19,sub)<=155
 line(L,788,R,788)
 txt(L,807,'毕业设计研究汇报    /    图文模型量化',9,'cn',sub)
 txt(R,807,f'{i:02d}   /   03',9.5,'ab',teal,'r')
def section(y,t):
 rect(L,y-11,3,12,teal);txt(L+10,y,t,13.4,'bold',navy)
def table(top,heads,rows,widths,height=29,hlt=None):
 assert abs(sum(widths)-W)<.1
 for j,row in enumerate([heads]+rows):
  y=top+j*height;strong=(j==hlt)
  rect(L,y,W,height,navy if not j else soft if strong else white if j%2 else light)
  x=L
  for idx,(v,dx) in enumerate(zip(row,widths)):
   font='bold' if not j or strong else 'cn'
   col=white if not j else teal if strong else ink
   txt(x+9 if idx==0 else x+dx/2,y+height/2+3.8,v,10.1,font,col,'l' if idx==0 else 'c',dx-10)
   x+=dx
 line(L,top+(len(rows)+1)*height,R,top+(len(rows)+1)*height)
def source(y,s):
 assert paragraph(L,y,s,W,8.7,13,sub)<=780
def cap(top,title,body,H=79):
 rect(L,top,W,H,soft);txt(L+14,top+22,title,12,'bold',teal)
 assert paragraph(L+14,top+44,body,W-27,10.6,17,ink)<=top+H-6
start(1,'01    研究进展','W4A4 恢复了问答能力，提升能否迁移？','我复现了 MASQuant 的图文问答流程，通过重新分组等改动让 4 位模型恢复了基本问答能力。进一步调整量化范围后，收益主要出现在看图读文字的 TextVQA。')
section(187,'先分清复现差距和研究改动')
table(203,['配置','TextVQA','OCRBench','比较条件'],[
 ['浮点 FP16','75.80','77.60','论文 77.90 / 79.30'],
 ['浮点 BF16','77.79','78.90','更稳定的参照'],
 ['W4A8 公开代码','53.83','72.00','论文 69.20 / 67.20'],
 ['W4A8 视觉权重改为 1','66.38','72.20','只改损失系数']], [167,93,100,W-360],26)
paragraph(L,353,'服务器全量成绩，分别为 5000 题和 1000 题。W4A8 在 TextVQA 仍未追平论文。原始 W4A4 最先完成的 1200 道 TextVQA 得 0 分，OCRBench 全量仅答对 1 道。',W,10,16,sub)
section(402,'固定 4 位推理和补偿，改变分组顺序')
txt(L,426,'按文字排序',10.5,'cn',sub);txt(L+126,426,'60.51',12,'ab',ink)
txt(L+196,426,'图文各自排序',10.5,'cn',sub);txt(L+315,426,'61.65',12,'ab',teal)
txt(R,426,'TextVQA   +1.14',11.5,'ab',teal,'r')
txt(L,450,'按文字排序',10.5,'cn',sub);txt(L+126,450,'65.00',12,'ab',ink)
txt(L+196,450,'图文各自排序',10.5,'cn',sub);txt(L+315,450,'67.80',12,'ab',teal)
txt(R,450,'OCRBench   +2.80',11.5,'ab',teal,'r')
paragraph(L,473,'以上两组均用 A8 校准参数、每 64 个通道分组、20% 补偿。后续改用 A4 校准，另做同题对照。',W,9.4,15,sub)
section(509,'换两批校准样本和随机种子后，单独看量化贡献')
table(525,['任务与规模','原方案','只调量化','只选答案','两项一起'],[
 ['TextVQA   1000 题 × 6 组','63.88','64.84','64.72','65.56'],
 ['OCRBench   1000 题 × 4 组','68.70','68.58','69.30','69.20'],
 ['DocVQA   226 题 × 6 组','83.13','83.17','83.51','83.18']], [165,82,88,88,W-423],26,1)
cap(648,'收益主要来自哪一步？','只调量化，TextVQA 平均提高 0.96 分。再加入答案改选，合计提高 1.68 分。另两个任务只调量化几乎没有收益，后续需要解释哪些信息在回答时丢失。',79)
source(751,'资料依据：项目复盘第 35 号记录，原文表 1，复验分组成绩。每个任务内重复使用相同题目。分数为百分制，DocVQA 按答案相似程度给分。语言层采用量化模拟，视觉编码器等部分仍保留浮点。'.replace('资料依据：','依据为'))
c.showPage()
start(2,'02    关键观察','能选对取件码，为什么自己写错了？','模型给现成答案打分、看着两个选项作答、独立写完答案，分别需要什么能力？我对同一组图片做了这三种检查。')
section(184,'同一张图，三种检查')
c.drawImage(str(base.parent/'synthetic/dev/dev-code-04-a.png'),L,h-201-130,195,130,mask='auto')
for j,(a1,b1,col) in enumerate([('事后比较两个答案','79571 的得分高于 79521',teal),('实际选择，交换一次顺序','两次都选中 79571',teal),('不提供选项，自己写','795571    多写了一个 5',ochre)]):
 y=212+45*j
 txt(L+216,y,a1,9.8,'cn',sub);txt(L+216,y+19,b1,13,'bold',col)
txt(L,349,'图为取件码原图。实验输入降到 24 个视觉词元。',8.8,'cn',sub)
section(384,'写完 795 的下一步，正确数字只排第二')
for j,(name,value,rk,col) in enumerate([('实际写出的数字','5','第 1 名',ochre),('正确答案所需','7','第 2 名',teal),('另一选项所需','2','第 4 名',sub)]):
 x=L+j*(W+12)/3;ww=(W-24)/3
 rect(x,400,ww,68,[redbg,soft,light][j]);txt(x+11,421,name,10,'cn',col)
 txt(x+10,454,value,25,'ab',col);txt(x+ww-10,452,rk,12,'bold',col,'r')
paragraph(L,489,'把候选限制在 7 和 2，模型更偏向正确的 7。自由生成时还可以写 5，所以它写成了 795571。这个例子说明，两个候选排序正确，仍可能漏掉真正有竞争力的错误。',W,10.6,17)
section(542,'128 张低分辨率图，逐张复查')
def smallrow(arm,name):
 d=a['ab-small-'+arm];e=d['comparison'];v=e['free_bad']
 return [name,str(e['free_ok']),str(d['images']['both']),str(v['both'])+' / '+str(v['n']) if v['n'] else '无错题']
table(558,['模型','自由答对','换序都选对','原错题中两次选对'],[smallrow(x,y) for x,y in [('bf','BF16 浮点'),('mas','MASQuant 第一批'),('mas2','MASQuant 第二批'),('split','SplitQ 两路 4 位')]], [166,98,106,W-370],25,2)
paragraph(L,706,'逐步回放还原了全部 128 个回答。第一批 9 张错误中，5 张在内容写完前出错，4 张已经写对却没停。另有 3 张原本自己写对，给了选项却没能两次都选对。',W,10.3,17)
source(757,'依据为数字图 dev-code-04 a 的原始逐步生成、候选排序复核和 5 组换序实测。表中列出 4 组，SplitQ 对应的浮点参照也为 128 张全部答对。每张图交换选项顺序后再答一次，两次均正确才算通过。')
c.showPage()
assert a['ab-real-mas']['comparison']['official_down']['both']==13 and a['ab-real-mas2']['comparison']['official_down']['both']==12
assert t['real']['orig_reproduced']==11
tf=load('trace_report.json')['foils']['bf']
assert tf['real']['original']==10 and tf['real']['error']==5 and tf['real']['orig_reproduced']==11
assert load('trace_report.json')['trace']['trace-small-mas']['original_same']==128
start(3,'03    研究方向','换了干扰项，浮点和量化模型都受影响','把另一张照片的答案换成量化模型自己曾写出的错答，选择题变难了。浮点模型在相同照片上也出现了同幅度下降，不能将这部分变化单独归因于量化。')
assert a['ab-real-split']['comparison']['official_down']['both']==8
section(184,'先看同一批 128 张真实照片')
table(201,['量化版本','正式分数下降','原候选排序正确','换序两次都选对'],[
 ['MASQuant 第一批','15 题','15 / 15','13 / 15'],
 ['MASQuant 第二批','13 题','13 / 13','12 / 13'],
 ['SplitQ 两路 4 位','8 题','8 / 8','8 / 8']], [159,109,120,W-388],23)
paragraph(L,314,'降分按 TextVQA 规则与对应浮点模型逐题比较。三次比较使用同一套图片，失分题有重合。换序测试的选项为两张配对照片各自的正确答案。',W,10.4,17)
section(365,'选取 11 张浮点满分、第一批量化零分的照片')
for j,(s,val,color) in enumerate([('干扰项来自另一张图',10,teal),('干扰项是模型自己的错答',5,ochre)]):
 y=396+j*33;txt(L,y,s,10.2,'cn',ink)
 for i in range(11):rect(L+151+i*25,y-12,21,15,color if i<val else light)
 txt(R-4,y,str(val)+' / 11',13,'ab',color,'r')
paragraph(L,459,'BF16 和第一批 MASQuant 都从 10 张降到 5 张。量化版新未通过的 5 张都两次选同一个字母。依赖选项位置也会造成失分。两种模型通过的题并不完全相同。',W,10.4,17)
cap(516,'下一步想验证的想法','第一批数字图的 9 个错例里，首次走错时有 6 个正确选择排第二。能否在校准时找出浮点原本写对、量化后却选错的位置，重点保住正确词的领先优势，同时单独保护结束时机？',84)
section(635,'怎样判断这条思路值得继续')
assert paragraph(L,662,'先在另外 256 张照片上，检查正确内容被挤到第二名的情况是否常见，再看两批 MASQuant 和 SplitQ 是否有共同规律。最后去掉所有选项，在相同位宽、补偿与解码开销下验证自由问答。',W,10.6,17)<716
txt(L,732,'想和导师讨论，是否把“写错内容”和“该停没停”分开设计校准目标？',10.7,'bold',teal,maxw=W)
source(757,'依据为 128 张真实图的正式评分、换序选择和第一批 20 张错例对照。11 张照片与 9 张数字图均按历史错误挑选，不能外推为总体准确率。错答的长度和格式可能改变，后续还要做等长对照。')
c.showPage()
c.save()
doc=PdfReader(str(dst))
assert len(doc.pages)==3
for page,key in zip(doc.pages,['63.88','79571','13 / 15']):
 s=page.extract_text()
 assert key in s and '\ufffd' not in s
 print(len(s),key)
print(dst)

