"""Validate the saved Monte Carlo frequencies and report the all-partition bounds."""
import csv
import html
import sys
from fractions import Fraction

import numpy as np

from design import DATA, FISH, PREVIOUS, ROOT, SCOPES, SETTINGS, digest, read, save, write_rows
from partitions import make_envelopes, UNIT, population_list


def main():
    cfg=read(SETTINGS);results=read(ROOT/'focal_results.json');part=read(ROOT/'partition_results.json')
    risk=read(ROOT/'selection_risk.json')
    summary=[]
    for name,r in results.items():
        with (ROOT/f'{name}_shuffles.csv').open() as fp:
            rows=list(csv.DictReader(fp))
        assert [int(row['replicate']) for row in rows] == list(range(cfg['focal_shuffles_per_scope']))
        gains=np.array([int(row['gain']) for row in rows]);values=np.array([int(row['output']) for row in rows])
        assert np.all(values-gains==r['D']) and np.all(values==np.clip([int(row['Q']) for row in rows],r['D'],r['n']))
        assert np.bincount(gains,minlength=6).tolist()==r['gain_counts']
        batches=gains.reshape(-1,5);hits=int(np.count_nonzero(batches.max(axis=1)==5))
        summary.append(dict(scope=name,D=r['D'],m=r['m'],new_orders=len(rows),plus5=int((gains==5).sum()),
                            ordering_probability=r['proportion'],MC_lower=r['simultaneous95'][0],MC_upper=r['simultaneous95'][1],
                            median=float(np.median(values)),batches_of_5=len(batches),batches_showing_plus5=hits,
                            output_selector95=r['original_selector_output']))
    write_rows(ROOT/'shuffle_summary.csv',summary)
    # Repeat the any-partition resource check with plain Python integers; retain
    # a worst-case certified ratio for each population, across every feasible N.
    pop={x['id']:x for x in population_list()};audited=[]
    with (ROOT/'any_partition_bounds.csv').open() as fp:
        table=list(csv.DictReader(fp))
    for row in table:
        d=int(row['D']);k=int(row['max_N']);counts=pop[row['id']]['counts'];majority=part['majority']
        env=make_envelopes(d,k,d+4)
        hits=[sum(min(majority,x//r) for x in counts) for r in range(1,env.shape[1])]
        largest=max(sum((int(v[t])-int(v[t-1]))*hits[t-1] for t in range(1,len(v))) for v in env)
        exact=Fraction(largest,majority*UNIT)
        assert exact<=1 and row['all_partitions_no_plus5']=='True'
        audited.append(dict(id=row['id'],target=d+5,largest_upper_ratio=str(exact),upper_ratio_float=float(exact)))
    write_rows(ROOT/'plus5_certificate.csv',audited)
    assert len(audited)==part['groups']==14 and part['new_partitions']==1400
    assert risk['total_failure_upper']<.05
    with (ROOT/'partition_trials.csv').open() as fp:
        all_trials=list(csv.DictReader(fp))
    assert len({(r['id'],r['replicate']) for r in all_trials})==1400
    assert min(int(r['certified_blocks']) for r in all_trials)==part['lowest_block_certificate']>=majority
    save(ROOT/'checks.json',dict(quantile_rows=2*cfg['focal_shuffles_per_scope'],partition_rows=len(all_trials),
                                 plus5_group_certificates=len(audited),largest_plus5_upper_ratio=max(x['upper_ratio_float'] for x in audited)))
    lines=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>重复打乱后的物种数下界</title><style>body{max-width:900px;margin:36px auto;padding:0 18px;font:16px/1.7 system-ui,sans-serif;color:#203244}table{border-collapse:collapse}th,td{border:1px solid #bdc9d1;text-align:right;padding:4px 9px}th:first-child,td:first-child{text-align:left}h1,h2{line-height:1.4}a{color:#145c79}</style>',
           '<h1>重复打乱后的物种数下界</h1><p>印度尼西亚 RAJA3 的同一次调查提供了两种统计口径。固定此前的参数，每种口径新增 10,000 次均匀随机排列。每次保留所有目击记录，区间算术核对了全部 20,000 个分位数输出。</p>',
           '<table><tr><th>口径</th><th>已见种数</th><th>多 5 种的次数</th><th>排列比例</th><th>排列比例区间</th><th>输出中位数</th><th>95% 选择器</th></tr>']
    for row in sorted(summary,key=lambda x:x['D']):
        label='仅鱼类' if row['scope']=='fish' else '含一条海龟'
        lines.append(f"<tr><td>{label}</td><td>{row['D']}</td><td>{row['plus5']:,}</td><td>{row['ordering_probability']:.2%}</td><td>{row['MC_lower']:.2%}–{row['MC_upper']:.2%}</td><td>{row['median']:g}</td><td>{row['output_selector95']}</td></tr>")
    lines.append('</table><p>区间估计的是在这张固定频数表上，均匀打乱一次会输出“多 5 种”的概率。采用二项精确区间，并对两个口径作 Bonferroni 校正，使两个区间的同时置信水平至少为 95%。原版论文公式（15）的选择器对两种口径都返回直接计数。</p>')
    fish=next(r for r in summary if r['scope']=='fish')
    lines.append(f"<p>将纯鱼类的 10,000 次排列按生成顺序每五次组成一批，2,000 批里有 {fish['batches_showing_plus5']:,} 批至少一次输出 103。多次尝试让这个数值容易出现。10,000 次排列共同使用了 2,428 次目击，对真实种数的覆盖保证仍取决于抽样设计。</p>")
    lines.append(f"<h2>重复改变 95% 方案的分块</h2><p>对上次预算允许尝试严格增益的 14 组，各新增 100 次完整随机打乱和重新分块。每次仍用 341 个互不重叠的块。全部 1,400 次的中位数至多为完整样本的观察种数。保留直接计数作下限后，额外提升均为 0。每个划分至少有 {part['lowest_block_certificate']} 块通过整数上界检验，决定中位数需要 171 块。</p>")
    lines.append('<p>本次额外 100 次划分也计入错误预算。在固定组及样本量、组内目击独立同分布的模型下，合并此前的保证与本次搜索，联合失败概率上界约为 '+f"{risk['total_failure_upper']:.4%}"+'。该校正只适用于指定的分块程序。调查汇总频数无法单独检验野外目击的独立性。</p>')
    lines.append('<details><summary>为何在这些数据上继续换分块也得不到多 5 种</summary><p>要让 341 块的中位数至少达到 D+5，必须有至少 171 块各自超过 z=D+4。以 Hᵢ 表示物种 i 在整份样本的次数。任意这 171 块中，能分到该物种至少 r 个记录的块数最多为 min(171, floor(Hᵢ/r))。对每个可行内部规模 N，用多项式系数的 384 位区间向上取整，构造每种在一个块有 s 个记录时的最高归一化贡献 a(s)。它对所有前缀和尺度取上界，归一化分母为 (1+δⱼ)z+δⱼN。块输出超过 z 时，该块各物种的归一化贡献之和必须严格超过 1。</p><p>对 r 从 1 累加 [a(r)−a(r−1)] min(171, floor(Hᵢ/r))，再对所有物种求和，得到任何 171 块总贡献的上界。每组、每个可行 N 的这个上界均至多为 171，所以任意划分都不能实现中位数多 5 种。此结论限于这批固定频数和 341 块的算法。</p></details>')
    lines.append('<p><a href="shuffle_summary.csv">排列结果表</a> · <a href="partition_trials.csv">重新分块记录</a> · <a href="plus5_certificate.csv">逐组任意划分上界</a> · <a href="protocol.json">参数与随机种子</a></p></html>')
    (ROOT/'report.html').write_text('\n'.join(lines))
    save(ROOT/'manifest.json',{p.name:digest(p) for p in ROOT.iterdir() if p.is_file() and p.name!='manifest.json'})
    print('Validated the frequency tables and all-partition upper bounds.')


if __name__=='__main__':
    main()
