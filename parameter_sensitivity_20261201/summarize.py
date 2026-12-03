"""Summarize the paired outputs, the audited parameter search, and the uniform probability bounds."""
from pathlib import Path
import json
import unicodedata
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment,Font,PatternFill
from shared_data import ROOT,OLD,PROTOCOL,COARSE,REFINE,VALID,STRUCT,sha,dump,cp

def zh_width(v):
    return sum(2 if unicodedata.east_asian_width(c) in 'FW' else 1 for c in str(v))

def publish():
    trials=pd.read_csv(ROOT/'paired_results.csv')
    search=pd.read_csv(ROOT/'search_summary.csv')
    bounds=pd.read_csv(ROOT/'structural_bounds.csv')
    cells=pd.read_csv(ROOT/'mean_cells.csv')
    audit=pd.read_csv(ROOT/'numerical_audit.csv')
    raw=np.load(ROOT/'paired_draws.npz',allow_pickle=False)
    assert json.loads((ROOT/'paired_seeds.json').read_text())['file_sha256']==sha(ROOT/'locked.json')
    assert json.loads((ROOT/'structural_seeds.json').read_text())['file_sha256']==sha(ROOT/'protocol.json')
    assert (raw['keys']==trials.key).all() and raw['out'].shape==(len(trials),VALID,2)
    for i,r in enumerate(trials.itertuples()):
        old,new=raw['out'][i].T
        assert (new>r.D).sum()==r.new_hits and (old>r.D).sum()==r.old_hits
        assert ((new>r.D)&(old==r.D)).sum()==r.new_only and ((old>r.D)&(new==r.D)).sum()==r.old_only
    assert abs(cells.per_cell_alpha.sum()-PROTOCOL['family_alpha']['all_parameter_upper_bounds']*
               cells.key.nunique()/len(trials))<1e-12
    for b in bounds.itertuples():
        q=cells[cells.key.eq(b.key)]
        if b.cells:
            assert len(q)==b.cells and q.orders.eq(STRUCT).all() and np.all(q.mu_lower.to_numpy()[1:]==q.mu_upper.to_numpy()[:-1])
            assert max(cp(int(x.possible),STRUCT,x.per_cell_alpha)[1] for x in q.itertuples())<=b.all_parameter_upper+1e-12
        else:assert b.all_parameter_upper==0 and b.repeats==0
    f=trials.merge(search[['key','legacy_trials','unique_settings','coarse','fine','inner_sizes','possible_inner_sizes','lifted_settings',
                           'Cmin','Cmax','eps_min','eps_max']],on='key',validate='one_to_one').merge(bounds,on='key',validate='one_to_one')
    assert (f.new_rate<=f.all_parameter_upper+1e-12).all() and (audit.validated_configs.sum()==search.unique_settings.sum())
    historic=pd.read_csv(OLD/'combined_results.csv').query("rule=='trained'")[['key','hits','trials','rate']].rename(
        columns={'hits':'historical_hits','trials':'historical_draws','rate':'historical_rate'})
    f=f.merge(historic,on='key',validate='one_to_one')
    f.to_csv(ROOT/'group_comparison.csv',index=False)
    fams=[]
    for fam,g in f.groupby(f.key.map({'workbook':'原始 Excel','raja21':'RAJA21'}).fillna(f.family)):
        fams.append(dict(family=fam,groups=len(g),old_median=g.old_rate.median(),new_median=g.new_rate.median(),
            old_best=g.old_rate.max(),new_best=g.new_rate.max(),uniform_upper=g.all_parameter_upper.max(),
            significant_improvements=int((g.significant_change&g.delta_pp.gt(0)).sum()),
            new_zero=int(g.new_hits.eq(0).sum()),proved_zero=int(g.all_parameter_upper.eq(0).sum())))
    sources=pd.DataFrame(fams)
    sources.to_csv(ROOT/'source_comparison.csv',index=False)
    stats=dict(groups=len(f),legacy_unique=int(f.legacy_trials.sum()),wide_unique=int(f.unique_settings.sum()),
        old_range=[int(f.legacy_trials.min()),int(f.legacy_trials.max())],old_median=float(f.legacy_trials.median()),
        new_range=[int(f.unique_settings.min()),int(f.unique_settings.max())],new_median=float(f.unique_settings.median()),
        all_integer_inner_sizes_actually_tried=int((f.inner_sizes==f.possible_inner_sizes).sum()),
        actual_N_above_n_settings=int(f.lifted_settings.sum()),validation_permutations=len(f)*VALID,
        paired_better=int(f.delta_pp.gt(0).sum()),paired_equal=int(f.delta_pp.eq(0).sum()),paired_worse=int(f.delta_pp.lt(0).sum()),
        significant_improved=int((f.significant_change&f.delta_pp.gt(0)).sum()),
        significant_declined=int((f.significant_change&f.delta_pp.lt(0)).sum()),
        fresh_all_zero_groups=int(f.new_hits.eq(0).sum()),deterministic_all_parameters_zero=int(f.all_parameter_upper.eq(0).sum()),
        uniform_95_excluded=int(f.all_parameter_upper.lt(.95).sum()),largest_upper_excluding_raja21=float(f.loc[f.key.ne('raja21'),'all_parameter_upper'].max()),
        highest_empirical_outside_raja21=float(f.loc[f.key.ne('raja21'),'new_rate'].max()),
        uniform_family_coverage=1-PROTOCOL['family_alpha']['all_parameter_upper_bounds'],mean_cells=len(cells),
        plans_and_draws_sha256={i:sha(ROOT/i) for i in ['protocol.json','locked.json','paired_seeds.json','structural_seeds.json','paired_draws.npz']},
        code_sha256={i:sha(ROOT/i) for i in ['shared_data.py','broaden.py','confirm.py','structural.py','audit.py','summarize.py']})
    dump(ROOT/'summary.json',stats)
    notes=[
        ('问题','固定某组的完整物种计数和一套参数，每次均匀随机排列所有个体目击。估计的事件是最终估计值严格大于实见种数 D。'),
        ('前次搜索','上表的 161 组各试 3 至 33 个组合，中位数为 30。C₀ 从 70 到 89，n 取 D+1、D+2 或 D+5，每组用 64 次打乱选参。此前的 RAJA21 另经过历史数据筛选。'),
        ('本次搜索','沿用固定样本、分位数、内部规模可提高的论文版本，C₀≥70。全部 161 组均复查，原有的 441 个预算不足组已逐组用区间算术核对。'),
        ('参数之间的关系','令 g(x)=x/(1+ln x)。给定 m 后需满足 m−1<C₀g(n)/ε≤m，程序用 ε=C₀g(n)/(m−η) 生成参数。改变 C₀、n 时同步调整 ε。'),
        ('探索范围','以有效常数 u=mε/g(N) 搜索，覆盖 N=n 和 N>n 两支。可行内层规模的首尾、接近 D 的连续整数及较大规模的线性和对数网格均列入考察。细化训练时保留原参数作候选。'),
        ('训练与复验','粗搜每组 80 个新排列，细搜每组 448 个独立排列。冻结结果后，每组另取 3,000 个新排列，原参数与新参数逐次配对。试过的组合数包含产生相同内部设计或严格增量事件的组合。'),
        ('显著改善','使用双侧精确配对 McNemar 检验，对 161 组用 Holm 校正，检验家族错误率 0.3%。各固定配置的频率区间另用精确二项区间，全组错误率 0.3%。'),
        ('全参数检验','每组的全参数上界覆盖所有事先固定的合法 C₀、n、ε，包含搜索网格之外的参数。11 组上界为数学上的零，其余上界含有限重新排列的统计误差。所有组的上界同时覆盖概率至少 99.6%。'),
        ('筛查范围','这份结果针对上张表中的 161 个可运行组。按站点年度或合并站点得到的多组可能共用真实记录。概率始终以各组已观测到的完整计数表为条件。'),
        ('重现','本机使用 /home/snowy/OSST/.venv/bin/python，依次运行 shared_data.py、structural.py、broaden.py、confirm.py、audit.py、summarize.py。锁定参数、种子、输入哈希、训练轨迹和逐次配对输出均保存在本目录。')]
    proof=[
        ('1. 可行范围','若 n≤D，最终截断直接排除增量。对 n>D，论文给出 N≥n 和 70g(N)≤mε<90g(N+1)。因 ε<1，所有可能的整数 N 都落在 D+1 至 max{q:70g(q)<m}。区间覆盖逐组检查首尾和连续性。'),
        ('2. 超出 D 的必要条件','令 K 的泊松均值 μ=cg(N)/ε，c=69.006275。K>m 时在值 1 处记权重。要使 2% 分位数大于 D，在前缀 Aₜ>D 上的泊松权重必须超过 98%。K 是公式的权重表示，观测序列始终使用全部 m 个个体。'),
        ('3. 处理所有内部规模','Dₜ≤D。在某个尺度 j 上，Aₜ>D 需要 Σᵢ hⱼ(rᵢ)>(1+δⱼ)D+δⱼN，其中 rᵢ 是前缀计数。对全部可行 N 作连续无缺口的整数分块，使用向外舍入的 Arb 区间包住每个系数，右端使用块的左端。正的归一化因子固定于该块。由此得到包含所有可能有利前缀的集合。'),
        ('4. 处理连续参数','由 g(N+1)/g(N)<1+1/(D+1)，可得 μ>max{cg(D+1),cm(D+1)/(90(D+2))} 且 μ≤cm/70。对该范围向外取整后划分相邻闭区间。若在最小均值时 P(K>m) 已达 2%，则任何参数和排列的最终输出都等于 D。'),
        ('5. 确定必要事件','对每个均值区间 [a,b] 取多个整数窗口 [s,e]。用区间算术验证 F_b(e)−F_a(s−1)>0.02。泊松分布函数随均值下降，所以区间内任何 μ 在每个窗口中的质量都超过 2%。一旦某个窗口完全缺少可能有利的前缀，该区间内所有参数在此次排列上均无法成功。'),
        ('6. 同时上界','对每个未定组用 1,024 次独立均匀排列计数通过所有必要窗口的次数。每个均值区间的真实成功率不高于其必要事件概率。对其作单侧 Clopper–Pearson 上界，再对组和均值区间作 Bonferroni 分配，总错误预算 0.004。取各组所有均值区间上界的最大值即表中的全参数上界。'),
        ('7. 交叉核对','逐一核查所有候选组合的样本预算和内层规模。用独立的切比雪夫递推交叉核对区间系数，在相同排列上比较必要事件与分位数公式，并核对原始逐前缀公式与快速确认程序的输出。数值审查计数见 numerical_audit.csv。')]
    cols={'key':'分组编号','family':'数据来源','site':'站点或分层','period':'调查期','m':'个体目击数','D':'实见物种数',
          'old_n':'原 n','old_C':'原 C₀','old_eps':'原 ε','new_n':'新 n','new_N':'新 N','new_C':'新 C₀','new_eps':'新 ε',
          'old_rate':'原参数频率','new_rate':'新参数频率','delta_pp':'变化（百分点）','trials':'新排列次数',
          'old_hits':'原参数成功数','new_hits':'新参数成功数','new_only':'仅新参数成功','old_only':'仅原参数成功',
          'holm_p':'Holm 校正 P 值','significant_change':'配对差异显著','old_lower':'原频率下限','old_upper':'原频率上限',
          'new_lower':'新频率下限','new_upper':'新频率上限','all_parameter_upper':'所有合法参数的概率上界',
          'legacy_trials':'以前搜索组合数','unique_settings':'本次搜索组合数','inner_sizes':'实搜不同 N 数',
          'possible_inner_sizes':'全部可行 N 数','Cmin':'最小实搜 C₀','Cmax':'最大实搜 C₀','eps_min':'最小实搜 ε','eps_max':'最大实搜 ε',
          'old_median':'原参数组间中位数','new_median':'新参数组间中位数','old_best':'原参数最高频率','new_best':'新参数最高频率',
          'uniform_upper':'来源内最高全参数上界','groups':'组数','significant_improvements':'显著改善组数',
          'new_zero':'本次零成功组数','proved_zero':'严格零上界组数','historical_rate':'上轮独立样本频率'}
    by_key=f[['key','family','site','period','m','D','historical_rate','old_rate','new_rate','delta_pp','old_hits','new_hits',
              'trials','old_only','new_only','holm_p','significant_change','old_n','new_n','new_N','old_C','new_C','old_eps','new_eps',
              'old_lower','old_upper','new_lower','new_upper','all_parameter_upper','legacy_trials','unique_settings',
              'inner_sizes','possible_inner_sizes','Cmin','Cmax','eps_min','eps_max']].sort_values('delta_pp',ascending=False)
    sheets={'如何阅读':pd.DataFrame(notes,columns=['项目','说明']),'按来源汇总':sources.rename(columns=cols),
            '逐组新旧参数':by_key.rename(columns=cols),'全参数上界依据':pd.DataFrame(proof,columns=['步骤','依据'])}
    percentage={cols[x] for x in ('old_rate','new_rate','historical_rate','old_median','new_median','old_best','new_best','uniform_upper',
                                   'old_lower','old_upper','new_lower','new_upper','all_parameter_upper')}
    out=ROOT/'参数搜索复核.xlsx'
    with pd.ExcelWriter(out,engine='openpyxl') as writer:
        for name,df in sheets.items():df.to_excel(writer,sheet_name=name,index=False)
        for s in writer.book.worksheets:
            s.freeze_panes='B2';s.auto_filter.ref=s.dimensions;s.sheet_view.showGridLines=False;s.row_dimensions[1].height=32
            for col in s.iter_cols():
                cell=col[0];label=cell.value
                cell.fill=PatternFill('solid',fgColor='204B51');cell.font=Font(bold=True,color='FFFFFF')
                s.column_dimensions[cell.column_letter].width=max(12,min(65,max(zh_width(v.value)+3 for v in col)))
                if label in ('说明','依据'):s.column_dimensions[cell.column_letter].width=115
                for v in col[1:]:
                    if label in percentage:v.number_format='0.00%'
                    if label=='变化（百分点）':v.number_format='+0.00;-0.00;0.00'
                    if label in ('说明','依据','步骤','项目'):
                        v.alignment=Alignment(wrap_text=True,vertical='center')
                        s.row_dimensions[v.row].height=50
    book=load_workbook(out,read_only=True,data_only=True)
    for name,df in sheets.items():assert book[name].max_row==len(df)+1
    book.close()
    print(stats['wide_unique'],stats['significant_improved'],stats['uniform_95_excluded'],out.name)

if __name__=='__main__':publish()
