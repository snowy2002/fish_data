import json,hashlib,html,math
from pathlib import Path
import pandas as pd,numpy as np
from flint import arb,ctx
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from reportlab.lib import colors
R=Path(__file__).resolve().parent;f=pd.read_csv(R/'search.csv');w=pd.read_csv(R/'winners.csv');v=pd.read_csv(R/'robustness.csv');pops=json.loads((R/'populations.json').read_text());protocol=json.loads((R/'protocol.json').read_text());cert=json.loads((R/'winner_certificates.json').read_text())
assert not json.loads((R/'errors.json').read_text());assert len(cert)==len(w)==29 and all(x['passed'] for x in cert)
expected=0
for p in pops:
 for n in protocol['n_grid'][p['id']]:
  for C in protocol['C0_grid']:
   if n>p['S'] and C*n/((p['N']-.5)*(1+math.log(n)))<1:expected+=3*(1+(C>=70))
assert expected==len(f)==36399
rows=[]
for p in pops:
 g=f[f.id==p['id']];D=p['S'];M=p['N'];positive=bool(len(g) and g.gain.max()>0)
 if len(g)==0:
  with ctx.workprec(256):assert arb('69.00628')*(D+1)/(1+arb(D+1).log())>M
 rows.append(dict(id=p['id'],dataset=p['dataset'],m=M,D=D,F1=p['counts'].count(1),F2=p['counts'].count(2),evaluations=len(g),best_output=int(g.output.max()) if len(g) else None,positive=positive,status='strict_gain' if positive else ('no_gain_in_grid' if len(g) else 'insufficient_budget_for_n_above_D')))
s=pd.DataFrame(rows);s.to_csv(R/'population_summary.csv',index=False)
rob=v.groupby(['id','version']).agg(new_orders=('output','size'),strict_gains=('gain',lambda x:int((x>0).sum())),min_output=('output','min'),max_output=('output','max')).reset_index();rob.to_csv(R/'robustness_summary.csv',index=False)
best=w.merge(rob,on=['id','version']);best.to_csv(R/'best_with_robustness.csv',index=False)
fam=s.assign(family=s.dataset.where(s.dataset.isin(['midfish','ltrm','nrmn','epa_nrsa','bbs']),'historical')).groupby('family').agg(groups=('id','size'),positive_groups=('positive','sum'));fam.to_csv(R/'family_summary.csv')
orig=pd.read_csv(R.parent/'analysis_20261130/counts.csv')['count'].to_numpy();new=np.array(next(x for x in pops if x['id']=='nrmn_af72da7f36')['counts']);assert np.array_equal(np.sort(orig),np.sort(new))
summary=dict(populations=50,total_records=sum(p['N'] for p in pops),full_orderings=150,search_evaluations=len(f),positive_groups=int(s.positive.sum()),eligible_groups=int((s.evaluations>0).sum()),positive_evaluations=int((f.gain>0).sum()),max_gain=int(f.gain.max()),certified_winners=len(cert),new_order_evaluations=len(v),new_distinct_orders=15*30,precision_bits=256,all_search_grid_entries_present=True)
(R/'summary.json').write_text(json.dumps(summary,indent=2))
sections=[('多数据集验证：找到15组严格提升，但增量和稳定性有限',
'从/home/snowy/OSST读取原有50组经验频数，合计9836879条计数记录；每组完整展开并进行三次固定随机打乱，未抽取半份样本。共有44组预算允许选择n>D；另外6组样本量不足。两个前缀分位数版本共36399次合法参数评估，其中15组出现严格提升，全部提升1种。有限网格未发现提升的组不被称为全参数不可能。'),
('1. 数据与参数范围',
'数据包括MidFish、LTRM、NRMN、EPA NRSA、BBS各8组，以及历史数据10组。这些是仓库中已有组，并非新获取的独立实地数据。协议在计算前保存，包含每组完整n网格和C0取值69.00628、70、70.5、71、72、74、76、80、90、120、200、500。公式（9）版允许最低常数69.00628；新版使用C0≥70。n覆盖D附近、D的若干倍数及预算上限。epsilon=C0*n/[(m-0.5)*(1+ln(n))]，保持规定样本量正好为完整m。数据和三个排列种子、排列哈希均保存，可重建输入。'),
('2. 哪些来源出现提升',
'MidFish为2/8组、LTRM为5/8组、NRMN为7/8组、EPA NRSA为0/8组、BBS为0/8组、历史数据为1/10组。共15/50组，或在44个可搜索组中15组。1745个配置输出超过D，但它们反复使用相同数据，不能把1745/36399解释为总体算法成功概率。共有29个“数据组×版本”最佳正增益结果。'),
('3. 固定最佳参数后，再检验顺序敏感性',
'每个最佳结果选定参数后，不再调整，另用30个新排列种子评估；两个版本共870次计算，对应15组各30个不同排列（两个版本共享验证排列）。这些是顺序敏感性实验，不是新增独立生态样本，更不是置信区间覆盖率实验。\n例如LTRM的40→41在新顺序中出现29/30次，39→40出现28/30次，51→52出现26/30次；NRMN的168→169出现23/30次。另一方面，MidFish某组26→27仅5/30次，历史鱼类8→9仅1/30次。所有这些数字都针对已选参数和固定频数，不能解释为已证实95%或99%的真实下界正确率。'),
('4. 原603种文件也有新排列得到604',
'本轮NRMN nrmn_af72da7f36与Excel中的物种次数多重集完全一致。在本轮rep=1、种子6760232448792706510下，取n=604、C0=72、epsilon=72*604/[(524181-0.5)*(1+ln(604))]，两个版本都得到Q=604、最终输出604。该整数结果已用独立系数构造和区间概率计算确认。\n它与上一轮“固定原先三种顺序时，所有合法参数均不能超过603”的结论不冲突：本轮换了排列。固定这次选中的参数，再换30个新排列，仅2次得到604，其余28次为603。因此不能把这次挑出的604描述成稳定提升。'),
('5. 数值核验与概率保证的区别',
'全部29个最佳正增益结果经过独立数值核验：采用直接Chebyshev多项式递推，与搜索中的正系数递推分离；用256位Arb包围系数，再以整数定点上下界确认所有前缀的整数输出；最后用Arb正则化不完全Gamma函数直接包围Poisson累计质量，认证F(Q-1)<0.02≤F(Q)。同时认证样本预算取整、内部规模条件及排列哈希。搜索网格完整性和6个预算不足组也通过检查。\n这认证的是“代码确实按给定公式算出这个整数”，不是“这个整数以95%概率小于真实自然总体支持”。同一数据搜索参数、挑排列后，单次固定参数的概率保证不能自动保留。前缀算法的已给单次证书也仍不足以直接宣称这些最佳结果有95%或99%覆盖保证。'),
('6. 如何解读这些结果',
'若把文件经验分布本身当完整总体，则真实支持就是D，输出D+1是高估。若文件只是自然总体的样本，则D+1可能是合理外推，但需要独立抽样模型及选择后的有效保证。当前可以支持的结论是：新算法在多种实际频数输入上确实能严格超过观察种数；在本轮网格中增量只有1，且顺序敏感性差异明显。不能据此声称发现了额外的真实物种，也不能声称全局最优或稳定优于直接计数。\n复现顺序：运行run.py；按winners.csv中记录的选择规则确定最佳配置；运行validate.py和report.py。原始Excel、PDF与历史实验未修改。')]
# Persist the selection rule as executable code, too.
(R/'select.py').write_text("from pathlib import Path\nimport pandas as pd\nr=Path(__file__).resolve().parent\nf=pd.read_csv(r/'search.csv')\nw=f.sort_values(['gain','p_cert_Q','C0'],ascending=[False,False,True]).groupby(['id','version']).head(1)\nw[w.gain>0].to_csv(r/'winners.csv',index=False)\n")
body='<meta charset="utf-8"><title>多数据集分位数验证</title><style>body{max-width:1150px;margin:35px auto;font:16px/1.8 sans-serif;padding:20px}table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ccd;padding:6px}p{white-space:pre-wrap}</style>'
for title,para in sections:body+='<h2>'+html.escape(title)+'</h2><p>'+html.escape(para)+'</p>'
b=best[best.version=='eq9'][['id','m','D','n','C0','epsilon','output','strict_gains','new_orders']].sort_values('id')
body+='<h2>公式（9）最佳结果与新顺序复核</h2>'+b.to_html(index=False)+'<h2>全部50组，包括无提升与预算不足组</h2>'+s.to_html(index=False)
(R/'report.html').write_text(body);(R/'report.txt').write_text('\n\n'.join(t+'\n'+p for t,p in sections)+'\n\n'+b.to_string(index=False))
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'));ps=ParagraphStyle('p',fontName='STSong-Light',fontSize=10,leading=16);hs=ParagraphStyle('h',parent=ps,fontSize=13,spaceBefore=10,spaceAfter=8);story=[]
for title,para in sections:story.extend([Paragraph(html.escape(title),hs),Paragraph(html.escape(para).replace('\n','<br/>'),ps),Spacer(1,5)])
story.append(Paragraph('公式（9）最佳结果与30个新排列复核',hs));data=[['数据组','D','输出','C0','新排列提升次数']]+[[x.id,str(x.D),str(x.output),str(x.C0),str(x.strict_gains)+'/30'] for x in b.itertuples()]
t=Table(data,colWidths=[180,45,45,55,110],repeatRows=1);t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('FONTSIZE',(0,0),(-1,-1),9),('GRID',(0,0),(-1,-1),.3,colors.grey),('BACKGROUND',(0,0),(-1,0),colors.whitesmoke),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(t)
SimpleDocTemplate(str(R/'report.pdf'),leftMargin=45,rightMargin=45,topMargin=35,bottomMargin=35).build(story)
manifest={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in R.glob('*') if x.is_file() and x.name!='manifest.json'};(R/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(summary,indent=2))
