from pathlib import Path
import json,hashlib,html
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
R=Path(__file__).resolve().parent;w=json.loads((R/'winner.json').read_text());f=json.loads((R/'fish_only.json').read_text());v=pd.read_csv(R/'robustness.csv');tab=pd.crosstab(v.scope,v.gain);tab.to_csv(R/'robustness_summary.csv')
sections=[('已找到：完整自然调查记录上的 +5 外推例',
'NRMN/RLS，印度尼西亚，Papua生态区，站点RAJA3，调查日期2014-08-25，survey_id=912344510。原始文件位于/home/snowy/OSST/data/public_ecology/02_community_abundance/reef_life_survey/raw/NRMN_global_reef_fish_20261104.csv。本例使用完整调查分组的有效记录，没有为提高输出而删减低频或高频物种。'),
('结果和参数',
'全部有效物种：170条原始记录，合计2429次目击、99种；C0=72，n=104，epsilon=0.5462741437529601，中间分位数Q=105，最终S_Q=min(104,max(99,105))=104，比已观察种数多5。\n鱼类口径：按原始class=Actinopterygii保留169条记录，合计2428次目击、98种；C0=72，n=103，epsilon=0.5421724553303239，Q=104，最终S_Q=103，同样多5。原分组额外的一条是Chelonia mydas（绿海龟，Reptilia），本报告明确区分两个口径。\n两个口径均令epsilon=C0*n/[(m-0.5)*(1+ln(n))]，保证规定样本量ceil(C0*n/[epsilon*(1+ln(n))])等于实际m。使用同一个固定种子237392889746148594，先按物种名排序的计数展开，再随机打乱。原版分位数候选和新版始终分位数规则均得到上述结果。原版最终计数/分位数选择器在这里会选择直接计数，不能把候选S_Q与选择器输出混为一谈。'),
('如何找到以及这份数据的特点',
'从NRMN原始表按完整survey_id及program/ecoregion/year两种自然粒度分组，保留method=1、合法双名物种和正整数计数；共13007个至少20种的候选分组，其中8521组预算允许n=D+5。两种分组存在重叠，不能当作独立样本。按完整频数的修正统计量筛选排序，进入第二个分组时找到本例；此前共计算28个合法参数/排列配置。筛选与定向搜索过程完整保留。\n本例99种中45种只出现1次、13种出现2次，稀有尾部显著；这为多项式补偿提供了较强的低频信号。该描述解释了为何值得搜索，但不是大多数数据都会外推的定理。'),
('高精度复核',
'原始调查行另行读取并汇总，与输入的99种计数逐项完全相同。两种口径均使用独立Chebyshev系数构造、256位Arb区间以及整数定点上下界，确认所有前缀整数输出；再直接以Arb不完全Gamma函数包围分位数累计质量。全部物种口径F(104)约0.01777648168307744<0.02且F(105)=1，因此Q=105。鱼类口径F(103)约0.01780231993905493<0.02且F(104)=1，因此Q=104。数值边界具有明确间隔，不靠浮点误差跨过整数。'),
('固定参数后的新排列检验与限制',
'每个口径固定参数后另用100个新随机排列：全部物种口径60次达到+5，平均提升3.94种；鱼类口径50次达到+5，平均提升3.54种。其余输出也完整保存。这是在固定频数上的顺序敏感性，不是100份独立生态样本，也不能把60%或50%解释为真实下界正确率。\n本例经过数据和参数筛选，只证明给定公式确实能输出D+5；没有证明这个挑选后的结果具有95%或99%的覆盖保证。epsilon是尾部质量容许量，不是失败概率。若把文件经验分布本身视为全部总体，D+5反而是高估；若视为未知自然总体的样本，还需要抽样模型和选择后有效性来解释。'),
('复现',
'运行：OPENBLAS_NUM_THREADS=1 /home/snowy/OSST/.venv/bin/python /home/snowy/fish_data/gain5_20261130/replay.py。该命令复现两种数据口径、两个前缀版本，并重新检查高精度分位数证书。source_survey_rows.csv保留完整原始调查行；winner_counts.csv与fish_only_counts.csv为两个输入频数表；certificate.json与fish_only_certificate.json为数值证书。')]
text='\n\n'.join(t+'\n'+p for t,p in sections);(R/'report.txt').write_text(text)
body='<meta charset="utf-8"><title>真实数据+5例</title><style>body{max-width:950px;margin:40px auto;font:16px/1.8 sans-serif;padding:20px}p{white-space:pre-wrap}td,th{padding:8px;border:1px solid #ccd}</style>'
for t,p in sections:body+='<h2>'+html.escape(t)+'</h2><p>'+html.escape(p)+'</p>'
body+=tab.to_html();(R/'report.html').write_text(body)
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'));ps=ParagraphStyle('p',fontName='STSong-Light',fontSize=10,leading=16);hs=ParagraphStyle('h',parent=ps,fontSize=13,spaceBefore=10,spaceAfter=8);story=[]
for t,p in sections:story.extend([Paragraph(html.escape(t),hs),Paragraph(html.escape(p).replace('\n','<br/>'),ps),Spacer(1,5)])
SimpleDocTemplate(str(R/'report.pdf'),leftMargin=45,rightMargin=45,topMargin=35,bottomMargin=35).build(story)
files=list(R.glob('*'))+[Path('/home/snowy/fish_data/multi_dataset_20261130/algorithm.py'),Path('/home/snowy/OSST/paper_reference.py')]
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file() and p.name!='manifest.json'};(R/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Report saved')
