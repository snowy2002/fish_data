from pathlib import Path
import json,hashlib,sys,html
import numpy as np,pandas as pd
from flint import arb,ctx
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
R=Path(__file__).resolve().parent;OLD=R.parent/'analysis_20261130'
s=json.loads((R/'summary.json').read_text());f=pd.read_csv(R/'intervals.csv');counts=pd.read_csv(OLD/'counts.csv')['count'].to_numpy()
assert s['unresolved']==[] and s['covered_sizes']==94027
assert f.iloc[0].low==604 and f.iloc[-1].high==94630
assert np.all(f.low.values[1:]==f.high.values[:-1]+1)
for seed in s['seeds']:
 seq=np.load(OLD/f'order_{seed}.npy');assert np.array_equal(np.bincount(seq),counts)
with ctx.workprec(256):
 assert arb('69.00628')*94630/(1+arb(94630).log())<524181
 assert arb('69.00628')*94631/(1+arb(94631).log())>524181
prior=pd.read_csv(OLD/'search.csv');witness=prior[(prior.seed==20261130)&(prior.version=='eq9')&(prior.n==604)&(prior.C0==70)].iloc[0].to_dict();assert witness['output']==603
(R/'audit.json').write_text(json.dumps(dict(passed=True,continuous_integer_coverage=True,all_histograms_match=True,budget_boundary_certified=True,attaining_witness=witness),indent=2))
sections=[('继续优化的结果：固定这三种顺序时，全参数最大输出为603',
'本轮不是又试了几个参数，而是对所有可行内部整数规模及全部样本前缀进行了自适应区间上界验证。对原先固定的三种随机打乱，两个前缀分位数算法在所有合法C0、n、epsilon下，输出均不能超过603。前一轮已有参数达到603，因此在这些固定顺序下，最大值就是603。此结论不扩展到所有可能的排列，也不涵盖另一个条件CDF/Rao–Blackwell算法。'),
('1. 比上一轮扩大了哪些范围',
'完整样本量m=524181，观察种数D=603。公式（9）版允许C0≥69.00628，本轮把该边界也包含，而不局限于前一轮的六个C0取值。由m=ceil(C0*n/[epsilon*(1+ln(n))])和epsilon<1得到69.00628*n/(1+ln(n))<m，因此n≤94630。新版内部规模N满足更强的70*N/(1+ln(N))<m，也包含在上述范围内。n≤603时输出被上限直接限制；需要检查的内部规模为604至94630，共94027个整数。C0和epsilon无需离散成网格，因为后续证明对全部非负混合权重成立。'),
('2. 为什么检查前缀就能覆盖所有C0和epsilon',
'令F_l(t)为前t条记录中恰好出现l次的物种数，D_t为前缀观察种数。固定内部规模N后，系数h_j(l)只依赖N及固定常数c=69.006275，不单独依赖C0或epsilon。每个尺度有Z_j,t=D_t+sum_l F_l(t)*(h_j(l)-1)，修正统计量为R_j,t=(Z_j,t-delta_j*N)/(1+delta_j)。原始前缀统计量为T_t=max(D_t,max_j R_j,t)，前缀整数输出A_t=min(N+1,max(1,ceil(T_t)))。\n区间检查证明：对所有上述N、三个固定顺序、每个前缀和每个活动尺度，R_j,t<603。又因为D_t≤603，所以T_t≤603，进而A_t≤603。所有Poisson权重非负，剩余质量放在1，因此这些值的任何分位数都≤603，无论C0和epsilon怎样改变权重。于是最终min(n,max(603,Q))也≤603。'),
('3. 如何避免网格漏检和浮点误判',
'采用109次自适应区间检查，将完整整数范围分成55个相邻、不重叠的区间；没有未决区间。每个区间用256位Arb包围ln(N)、系数及正递推，显式处理多项式次数ceil和尺度数floor的变化。对区间内可能的每个次数取系数上包络，不假定统计量关于N单调。\n把系数上界向上取整到分母2^32的定点数，再用int64精确计算前缀频数的加权和。程序验证所有中间加法的绝对值界，避免溢出；判断是否≤603用整数不等式完成，不靠浮点容差。显示出来的602.9977480700607只是所有已认证尺度上界的近似最大值，接受/拒绝判断本身是整数运算。\n每种顺序有24889个会改变相关频数的事件；事件之间统计量恒定，故包括全部524181个前缀，另单独涵盖t=0的输出1。三种顺序均逐项核对完整物种频数。该证书属于有限计算与区间算术验证，不是证明助理中的形式化证明。'),
('4. 最大值可达到，但无法严格超过',
'一个已有可行例为公式（9）版本、种子20261130、n=604、C0=70、epsilon=C0*n/[(m-0.5)*(1+ln(n))]≈0.010894635。此前计算得到Q=603、最终输出603。更直接地说：当n≥603时，max(D,Q)这一步本来就保证最终输出至少603；本轮又证明它至多603。因此对这些固定顺序，所有合法n≥603的最终输出都是603。继续在这些参数之间迭代，不能产生604。'),
('5. 这一结果的适用边界',
'这是针对提供的固定频数和三种固定排列的确定性结论，不依赖生态样本是否独立同分布，也不是关于真实总体种数等于603的判断。它不证明所有可能排列都无法外推；若专门挑选有利排列，则改变了数据依赖的选择过程，原单次概率保证不能自动沿用。\n如果转而研究support_rb_explicit_success.pdf中的条件CDF算法，需要实现其完整条件分布或有误差保证的数值方法。本轮前缀证书不能代替那个算法的分析。若修改theta、修正项或内部系数，则已经改变算法，也必须重新论证正确性。实验目标应允许结果为“该算法在此输入上没有外推”，不能把找到大于603的数字本身当作验证正确。'),
('6. 复现与文件',
'执行：OPENBLAS_NUM_THREADS=1 /home/snowy/OSST/.venv/bin/python search.py，然后运行report.py。search.py读取上一轮保存的三种顺序，输出intervals.csv与summary.json；report.py核对范围覆盖、频数和预算边界，输出audit.json和报告。输入Excel和PDF未修改；上一轮结果保持原位。')]
text='\n\n'.join(t+'\n'+p for t,p in sections);(R/'report.txt').write_text(text)
body='<meta charset="utf-8"><title>参数全范围验证</title><style>body{max-width:950px;margin:40px auto;font:16px/1.85 sans-serif;padding:20px}p{white-space:pre-wrap}</style>'
for t,p in sections:body+='<h2>'+html.escape(t)+'</h2><p>'+html.escape(p)+'</p>'
(R/'report.html').write_text(body)
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'));pstyle=ParagraphStyle('p',fontName='STSong-Light',fontSize=10,leading=16);hstyle=ParagraphStyle('h',parent=pstyle,fontSize=13,spaceBefore=10,spaceAfter=8);story=[]
for t,p in sections:story.extend([Paragraph(html.escape(t),hstyle),Paragraph(html.escape(p).replace('\n','<br/>'),pstyle),Spacer(1,6)])
SimpleDocTemplate(str(R/'report.pdf'),leftMargin=45,rightMargin=45,topMargin=35,bottomMargin=35).build(story)
paths=list(R.glob('*'))+[OLD/f'order_{s}.npy' for s in s['seeds']]+[OLD/'run.py']
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file() and p.name!='manifest.json'}
(R/'manifest.json').write_text(json.dumps(manifest,indent=2));print('PASS: all 94027 sizes, three orders, exact integer acceptance; report saved')
