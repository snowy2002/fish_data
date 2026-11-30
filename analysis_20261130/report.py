from pathlib import Path
import json,hashlib,html
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
R=Path(__file__).resolve().parent
f=pd.read_csv(R/'search.csv');a=json.loads((R/'amplification.json').read_text());audit=json.loads((R/'audit.json').read_text())
sections=[
('NRMN 新分位数算法：参数搜索与置信度可行性',
'结论：在全部524,181条记录、603个已观察物种上，两个前缀分位数版本的2,238次配置评估，最大输出均为603，未发现严格外推。95%和99%的独立分块放大实验，加入全部观测种数作为保底后，也均输出603。这是有限网格结果，不是原始输出在连续参数空间上的全局最优证明。'),
('1. 数据与版本',
'Excel的两个工作表分别提供603个物种的频数和目击次数频数表；两者逐项一致，总目击数524181，其中单例48种、双例37种。文件标注来自此前nrmn_af72da7f36组，不能当成独立新增生态群落。没有原始观测顺序或独立调查单位标识。本实验展开全部计数并用三个固定种子随机打乱，三次打乱共享同一份数据，不是三个独立自然样本。\n用户指明的公式（9）位于support_fixed_m_explicit_confidence.pdf，对应S_Q=min(n,max(D_m,Q))；该文最终选择器是公式（15）。另一份带“(1)”的PDF始终使用分位数，并把内部规模增大到N，最终输出在公式（11）。本轮实际实现这两个版本。support_rb_explicit_success.pdf的条件CDF与条件均值估计是第三种构造，不能用一次打乱或数次打乱的平均替代；本轮未实现其精确条件求和。'),
('2. 参数如何使用',
'固定样本量m后，C0、n和epsilon不能独立任意选择，必须满足m-1<C0*n/[epsilon*(1+ln(n))]≤m。本轮取epsilon=C0*n/[(m-0.5)*(1+ln(n))]，保证规定样本量正好等于全部记录数。C0搜索70、90、120、200、500、1000；n取protocol.json中完整网格，包括603附近以及到93170的对数网格。仅保留0<epsilon<1的参数。每个版本每个打乱有373个合法配置。\nC0是样本预算常数；n是最终输出上限，想超过603必须n≥604；epsilon是有效支持尾部质量容许量，不是失败概率。失败概率应另记为alpha，例如95%对应alpha=0.05。'),
('3. 现有单次置信度公式达不到95%：覆盖所有合法参数的检查',
'这一结论并不依赖有限搜索网格。对新版本有70*N/(1+ln(N))≤m*epsilon<m；对公式（9）版本相同关系以n替代N。用256位Arb区间验证可得内部规模最多93170。由于h_j(k_j+1)=1，F_j≥1，故B_c(N)≥16*(4^(J+1)-1)/(3*N)。审计把全部整数1≤N≤93170划分为二进区间，利用每段左端的J下界和右端的N上界，逐段认证上述下界大于1.2。完整区间证书保存于audit.json。\n因此原公式（9）的E_Q>1.2，文档给出的分位数候选置信度为1-q0=32701/49000≈66.7367%。新版的U_N=min(13/40,64*B_c(N)/225)=13/40，E_N≥50*U_N/49=65/196，所以其显式认证成功率最多131/196≈66.8367%。n=1是成功率为1的平凡例外，但输出只能为1。\n这证明的是：对这份预算，所给显式分位数证书没有能达到95%或99%且输出超过603的可行参数；不证明算法真实成功率低，也不排除未来更紧的证明。原文计数/分位数选择器可能认证很高的成功率，但那时输出计数，不能把它的保证转移给未经选择的S_Q。'),
('4. 实际全样本输出',
'两个版本、三个打乱的最大S_Q均为603；最大中间分位数Q也为603。例如第一个打乱、n=604时，C0=70对应epsilon≈0.010894635，原版Q=603；C0=90时epsilon≈0.014007388，Q=588；C0=200时epsilon≈0.031127529，Q=552；C0=1000时Q=442。最终均由max(D_m,Q)保底至603。请以search.csv中的精确小数为准。\n固定全部样本量后，增大C0必须同时改变epsilon或n。原版在n固定时，内部均值mu约等于(c/C0)*m；C0增大使分位数使用的前缀变短，发现的种类减少。新版提升N后，mu约停留在(c/90)*m，且修正项delta_j*N增大；因此增大C0并不会自动增大输出。'),
('5. 95%与99%的合法放大及多参数搜索',
'另固定六个候选：(n,C0)为(604,70)、(604,90)、(800,70)、(800,90)、(1000,70)、(1000,90)，仍使用新版。每个候选把一条打乱后的完整记录拆成互不重叠的k个块，每块运行一次，再取中位数；无效epsilon配置跳过。在原始观测独立同分布、且所给单次定理成立的前提下，块间独立。取最小奇数k，使6*Pr[Bin(k,q0)≥(k+1)/2]≤alpha，允许最后在六个候选中选最大值。不同候选共享数据不影响这个并合界。\n95%时k=49，每块10697条；五个合法候选的中位数都是337，族失败上界0.045856。99%时k=73，每块7180条；一个合法候选中位数303，族失败上界0.009364。分别加入完整样本计数603作为保底，最终都为603。剩余记录也包含在完整计数中。\n这里给的是“最终报告值不超过真实支持大小”的同时保证；搜索不同epsilon后不能不加说明地声称保留某个统一epsilon的有效支持下限。对同一批样本反复换种子、或反复计算同一确定算法，不产生所需的独立重复。'),
('6. 为什么大于603还不能单独宣布成功',
'若把文件经验分布当成完整总体，其真实支持就是603，任何更大的下界都是高估。若把它当作海洋未知总体的样本，则大于603可能是合理的未见物种推断；但前提是观测模型和经搜索校正后的覆盖保证成立。本表把区域内目击聚合，无法仅由频数证明独立同分布。随机打乱改变顺序但不会消除调查地点、时间或群聚依赖。\n正确使用流程应为：先指定alpha与要报告的保证；明确独立样本单位；固定候选集合与样本预算；用独立先导数据选参，或为全部候选分配总失败预算；在合法候选中最大化下界。当前数据与文档证书下应诚实报告603，不应以输出变大为目标取消修正或忽略多重搜索。'),
('7. 实现核对与复现',
'系数使用256位Arb正递推，和独立的Chebyshev多项式系数实现比较了1622个系数；还复现了新版PDF的构造例：m=16057、D=81、n=100、C0=90、epsilon=0.1，得到Q=95及最终输出95，说明程序并非写死为观察种数。前缀只在统计量改变的事件处更新，用Poisson CDF/SF差分精确对应整段权重，不抽取随机Poisson前缀。输出搜索使用浮点数组并检查整数和分位数边界；这不是对每个输出的全区间形式化认证。\n审计认证了参数预算范围的不可行性推导并交叉检查系数；没有重新证明所有上传PDF及其引用的外部有限证书。分块的概率声明以所给定理成立为条件。复现命令：/home/snowy/OSST/.venv/bin/python run.py，然后运行audit.py和report.py。原PDF、Excel均未修改。')]
# Derive table and exact small examples directly from output.
summary=f.groupby('version').agg(evaluations=('output','size'),max_output=('output','max'),max_Q=('Q','max'),strict_gains=('gain',lambda x:int((x>0).sum())))
summary.to_csv(R/'summary.csv')
body='<meta charset="utf-8"><title>NRMN新算法验证</title><style>body{max-width:1000px;margin:40px auto;font:16px/1.8 sans-serif;padding:20px}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:8px}p{white-space:pre-wrap}</style>'
text=[]
for title,para in sections:
 body+=f'<h2>{html.escape(title)}</h2><p>{html.escape(para)}</p>';text.append(title+'\n'+para)
body+='<h2>搜索汇总</h2>'+summary.to_html()+'<h2>n=604的逐参数结果（第一次打乱）</h2>'+f[(f.n==604)&(f.seed==20261130)][['version','C0','epsilon','N','Q','output','p_cert_Q']].to_html(index=False)
(R/'report.html').write_text(body);(R/'report.txt').write_text('\n\n'.join(text))
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'));p=ParagraphStyle('p',fontName='STSong-Light',fontSize=10,leading=16);h=ParagraphStyle('h',parent=p,fontSize=13,spaceBefore=12,spaceAfter=8)
story=[]
for title,para in sections:
 story.extend([Paragraph(html.escape(title),h),Paragraph(html.escape(para).replace('\n','<br/>'),p),Spacer(1,6)])
SimpleDocTemplate(str(R/'report.pdf'),leftMargin=45,rightMargin=45,topMargin=35,bottomMargin=35).build(story)
manifest={str(x.relative_to(R.parent)):hashlib.sha256(x.read_bytes()).hexdigest() for x in R.parent.glob('*') if x.is_file()}
manifest.update({str(x.relative_to(R.parent)):hashlib.sha256(x.read_bytes()).hexdigest() for x in R.glob('*') if x.is_file() and x.name!='manifest.json'})
(R/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False));print(summary.to_string());print('Report and manifest saved')
