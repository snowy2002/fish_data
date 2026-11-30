"""Summarize the actual 95% outputs and record input and order hashes."""
import hashlib
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from run import DATA, OSST, ROOT, focal, load, write_json


def make_report():
    s = load(ROOT/'summary.json')
    a = load(ROOT/'median_audit.json')
    protocol = load(ROOT/'protocol.json')
    assert focal() == s['focal']
    budgets = pd.read_csv(ROOT/'group_budgets.csv')
    grid = pd.read_csv(ROOT/'median_grid.csv')
    assert len(budgets) == s['groups'] and len(grid) == s['median_configurations']
    assert int((budgets.max_block_cap > budgets.D).sum()) == a['input_groups'] == 14
    assert a['all_certified'] and a['worst_block_count'] >= a['majority']
    # Directly report the optimum over the admissible continuum of single selectors.
    # No n at all is feasible if Cmin >= m, in which case leave the result empty.
    best = budgets[['id','alias','kind','m','D','max_full_cap']].copy()
    best['best_single_selector_95'] = best[['D','max_full_cap']].min(axis=1).astype('Int64')
    best.loc[best.max_full_cap==0,'best_single_selector_95']=pd.NA
    best.to_csv(ROOT/'single_selector_outputs.csv',index=False)
    assert (best.best_single_selector_95.dropna() <= best.loc[best.best_single_selector_95.notna(),'D']).all()
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    title=ParagraphStyle('title',fontName='STSong-Light',fontSize=19,leading=26,spaceAfter=13)
    sub=ParagraphStyle('sub',fontName='STSong-Light',fontSize=13,leading=18,spaceBefore=12,spaceAfter=6)
    normal=ParagraphStyle('body',fontName='STSong-Light',fontSize=10.5,leading=17,spaceAfter=7,wordWrap='CJK')
    story=[]
    def add(content,style=normal):
        story.append(Paragraph(escape(content),style))
    def table(rows,widths):
        box=Table(rows,colWidths=widths,repeatRows=1)
        box.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('FONTSIZE',(0,0),(-1,-1),10),
                                  ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f1f6')),
                                  ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#bbc6cd')),
                                  ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([box,Spacer(1,10)])
    add('在 95% 成功概率要求下重新计算物种数下界',title)
    add('印度尼西亚 RAJA3 站的 RLS 调查记录了 98 种鱼。按文档的置信度选择器，这次能报告的下界为 98。含同场一条海龟目击时，下界为 99。两种统计口径都未取得有 95% 保证的额外 5 种。')
    table([['统计口径','目击次数','已见物种','选中排列的分位数输出','95% 选择器'],
           ['仅鱼类','2,428','98','103','98'],['全部有效物种','2,429','99','104','99']],
          [90,73,70,135,80])
    add('这里的成功概率针对从同一分布独立重新取样。按论文的成功事件，输出应介于 min(ε 有效支持大小, n) 和 min(真实支持大小, n) 之间。实际调查的逐次目击是否独立，无法由汇总频数验证。')
    add('哪个公式提供置信保证',sub)
    add('原版公式（9）定义两个候选，定理 1 对公式（15）的完整选择器给出保证。上一次将 66.74% 直接归给原版单独的分位数候选，超出了该定理的陈述范围。旧表中的 p_cert_Q 字段应按此更正解读。')
    add('在仅鱼类的原参数 C0=72、n=103、ε≈0.5421724553 下，公式（15）选择直接计数。用 256 位区间计算二项分布下尾，得到其固定参数失败上界约 1.1723e-634。新版定理适用于每次都取分位数的估计量，此处内部规模 N=n，其单次显式成功概率下界约 66.84%。')
    add('只做一个预先指定的验证时需要多少样本',sub)
    add('新版对单次失败的统一上界为 q0=16299/49000。固定一组参数，对 k 份独立新样本分别运行并取中位数。中位数失败要求至少 (k+1)/2 份失败。精确二项尾和在 k=21 时为 5.4929%，在 k=23 时为 4.7312%。因此按此通用界，23 是首个达到 95% 的奇数。')
    add('要保留原来的 98 → 103 参数，每份要求 2,428 条，23 份共 55,844 条。把已有的 2,428 条分成 23 份，每份只有 105 条，新版允许的最高 n 为 3。即使改用 C0=70 并在 0<ε<1 内最大限度压缩预算，n=103 仍需每份至少 1,280 条。这些数量是所列方法的预算，新的输出由实际样本决定。')
    story.append(PageBreak())
    add('允许挑选数据组和参数时的 95% 检查',title)
    add(f'检查了 {s["groups"]:,} 个不同研究分组或物种筛选口径，部分分组的观测有重叠。最大样本量为 {s["sample_cap"]:,}。分组包括此前的 50 组、NRMN 调查及区域年度分组、RAJA3 纯鱼口径，重复的 8 个 NRMN 分组仅计一次。')
    add('单次选择器的全部可行参数',sub)
    add('按两百万条的保守预算上限，n 或 N 最多为 403,060。系数定义给出 F_j≥1，故 B ≥ 16(4^(J+1)−1)/(3N)。将整数范围按 2 的幂分段，分别以区间两端包围 J 和 N。计算确认每段中 B 均大于 q0 且 64B/225 ≥ 13/40。因此新版非平凡单次显式成功率至多为 131/196，原版选择器在这些预算的全部可行参数上选计数。')
    add('为保护在同一数据上选参，对各个 n 以 ε0=69n/[m(1+ln n)] 同时控制所有合法 ε 的计数下侧错误。有效支持大小随 ε 增大而下降。对各 n 的二项 Chernoff 上界求和，再对最多 262,144 个固定研究对象求和，所得失败上界小于 1.16e-19。单次选择器在 n≥D 时达到 D。')
    add('对多个研究对象同时使用分块中位数',sub)
    add('给直接计数预留 0.001 失败预算，给中位数预留 0.049。按固定采样框架和组大小，预留 262,144 个研究对象、三个 C0 值（70、72、90）和每个块预算能支持的所有整数 n。每个 C0、n 用预定公式 ε=C0n/[(块长−0.5)(1+ln n)]。每组只生成一个新的均匀排列，保存后分成互不重叠的块，余数仍计入完整观察数。')
    add(f'本设计使用 {s["k"]} 块，每块 n 的全局上限为 {protocol["max_candidate_n_per_block"]}。对候选族取并集上界后，中位数程序的失败界约为 0.046079。允许在这批数据和参数中选择。这一块数反映本次保守的多重搜索设计。组间可以重叠，单个研究对象内的独立同分布假设仍需成立。')
    add(f'只有 {a["input_groups"]} 组的每块样本量允许 n>D。实际评估 {len(grid)} 组参数，合计 {s["block_evaluations"]:,} 次块内运算。将中位数和全部记录的观察种数取较大者，再截断至 n，最大额外提升为 0。')
    add(f'另对保存的块划分核对了全部 {a["checked_group_internal_sizes"]:,} 个“分组、内部规模”组合。单个物种在前缀中的次数不会超过其在该块中的总数，由此可用 384 位系数区间及整数加权求和，为该块所有可能前缀建立上界。每个组合至少有 {a["worst_block_count"]} 块的输出至多为完整 D，而决定中位数只需 {a["majority"]} 块。此次搜索中即使细化参数也无法在这些块划分上获得 +5。')
    pdf=SimpleDocTemplate(str(ROOT/'report.pdf'),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=38,bottomMargin=38)
    pdf.build(story)
    record = dict(two_focal_binomial_tails_crosschecked=True, focus_replayed_from= str(DATA/'gain5_20261130/replay.py'),
                  family_validity='Uniform high-probability statements are for the specified iid fixed-size model and family. For the median experiment independence is over observations and the single independent permutation. No assumption of independence between candidate groups.',
                  primary_proofs=[str(DATA/'support_fixed_m_explicit_confidence.pdf'),str(DATA/'support_fixed_m_explicit_confidence (1).pdf')])
    write_json('validation.json',record)
    paths=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts]
    paths.extend([DATA/'gain5_20261130/candidates.json',DATA/'gain5_20261130/fish_only.json',DATA/'gain5_20261130/winner.json',
                  DATA/'multi_dataset_20261130/populations.json',DATA/'multi_dataset_20261130/algorithm.py',OSST/'paper_reference.py'])
    write_json('manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

if __name__=='__main__':
    make_report()
