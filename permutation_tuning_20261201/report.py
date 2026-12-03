"""Render the completed experiment, its probability bounds and the source files."""
import csv
import json
import math
from pathlib import Path
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text())


def pct(v):return f"{100*v:.3f}%"


def main():
    jobs=read("validation_results.json")
    site=read("site_validation_results.json")[0]
    extra=read("larger_gain_results.json")[0]
    proof=read("all_parameter_upper.json")
    data=read("frozen_site.json")
    audit=read("audit.json")
    original=read("frozen_designs.json")
    names={"workbook_2013":"原始 Excel，Exmouth to Broome 2013","raja3_fish":"RAJA3，2014 年单次调查",
           "region_year_f21c9ad99f78":"Manning–Hawkesbury，2015","eq9_candidate":"同一区域，旧文式（9）候选",
           "additional_site":"RAJA21，2014 年完整站点","larger_RAJA21_gain":"RAJA21，更大增量"}
    counts={"workbook_2013":(524181,603),"raja3_fish":(2428,98),"region_year_f21c9ad99f78":(78580,188),
            "eq9_candidate":(78580,188),"additional_site":(19734,154),"larger_RAJA21_gain":(19734,154)}
    # Split the last 0.001 budget between the user's primary gain and the
    # stronger preselected two-species gain on the same frozen configuration.
    d=counts[extra["label"]][1]
    small_hits=sum(v for k,v in extra["output_counts"].items() if int(k)>d)
    split_alpha=extra["one_sided_alpha"]/2
    small=dict(extra,gain_needed=1,hits=small_hits,rate=small_hits/extra["trials"],
               lower=float(beta.ppf(split_alpha,small_hits,extra["trials"]-small_hits+1)))
    extra=dict(extra,lower=float(beta.ppf(split_alpha,extra["hits"],extra["trials"]-extra["hits"]+1)))
    small["one_sided_alpha"]=extra["one_sided_alpha"]=split_alpha
    for r in (small,extra):
        r["sufficient_independent_orders"]={str(q):math.ceil(math.log1p(-q)/math.log1p(-r["lower"])) for q in (.95,.99)}
    singles=[site,small,extra,*[v for v in jobs if v["phase"]=="single"]]
    (ROOT/"reported_single_rates.json").write_text(json.dumps(singles,indent=2)+"\n")
    trs=[]
    for x in singles:
        label=x["label"];s=x["design"];m,d=counts[label]
        constant=f"{s['C0']:.9f}".rstrip("0").rstrip(".")
        trs.append(f"<tr><th>{names[label]}</th><td>{m:,}</td><td>{d}</td><td>{s['n']}</td>"
                   f"<td>{constant}</td><td>{s['eta']}</td><td>{s['epsilon']:.12g}</td>"
                   f"<td>≥{d+x.get('gain_needed',1)}</td><td>{x['hits']:,}/{x['trials']:,}</td>"
                   f"<td>{pct(x['rate'])}</td><td>{pct(x['lower'])}</td></tr>")
    with (ROOT/"validation_trials.csv").open() as fp: all_rows=list(csv.DictReader(fp))
    batches=[]
    for x in jobs:
        if x["phase"]!="batch":continue
        label=x["label"]
        baseline=next(r for r in jobs if r["label"]==label and r["phase"]=="single")
        trials=[r for r in all_rows if r["label"]==label and r["phase"]=="batch"]
        for target,k in baseline["sufficient_independent_orders"].items():
            hits=sum(int(r["success"]) and int(r["attempts_used"])<=k for r in trials)
            batches.append(f"<tr><th>{names[label]}</th><td>{int(float(target)*100)}%</td><td>{k}</td>"
                           f"<td>{pct(1-(1-baseline['lower'])**k)}</td><td>{hits:,}/{len(trials):,}</td></tr>")
    long_text="，".join(f"{k} 种有 {v} 次" for k,v in extra["output_counts"].items())
    source=audit["site_source"]
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>随机换序的参数优化与独立验证</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1120px;color:#172f32;margin:38px auto;padding:0 18px}}h2{{margin-top:1.7em}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}}td,th{{text-align:right;border-bottom:1px solid #c5d6d6;padding:.4em}}
th:first-child{{text-align:left}}thead{{background:#e9f2f1}}.eq,pre{{background:#f1f5f4;padding:.65rem 1rem;overflow:auto}}a{{color:#006568}}</style>
<main><h1>随机换序的参数优化与独立验证</h1>
<p>把每个物种按计数展开为个体序列，每轮对这 m 条记录做一次普通均匀随机排列。
主要事件为最终下界 Ŝ 严格大于完整频数表的实见种数 D，扩大增量的实验另外列出目标值。
参数与确认样本的随机种子分开。下面的命中率及区间均以本次完整频数表为条件。</p>
<h2>固定参数的单次打乱</h2><div class="table"><table><thead><tr><th>数据</th><th>观测数</th><th>D</th><th>n</th>
<th>C₀</th><th>η</th><th>ε</th><th>成功条件 Ŝ</th><th>验证命中</th><th>命中率</th><th>单侧下限</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table></div>
<p>用 ε=C₀n/[(m−η)(1+ln n)] 确保预算向上取整恰为 m。表内 ε 为显示近似值。主要算法为新版式（11）。
其中 Manning–Hawkesbury 另给出一个 C₀&lt;70 的旧文式（9）候选。旧文最终的式（15）有独立选择规则。
<a href="frozen_designs.json">两份原表与区域数据的完整参数</a> · <a href="frozen_site.json">RAJA21 参数及逐种频数</a>
 · <a href="frozen_larger_gain.json">更大增量参数</a></p>
<p>RAJA21 是作为补充实验搜索到的另一个印尼站点。原始 CSV 中该站点 2014 年包含 {len(source['survey_ids'])} 个调查编号，
观测日期为 {', '.join(source['dates'])}。全部 {source['observations']:,} 条计数的 {source['D']} 个物种均标作辐鳍鱼，其中 {source['F1']} 种只出现一次，
{source['F2']} 种恰好出现两次。选择站点时覆盖全年份站点和单年度站点两种完整分组，并以此前的稀有物种检验限制外部参数 n。
此次把 1% 的物种下界风险平均分给四类分组，每个框预留两个分类口径。该校准下 RAJA21 允许的最大 n 为 {data['bound']}。
对实地总体的这种保证需要固定抽样框且框内独立同分布。对随机顺序的实验可直接在给定频数表上解释。
<a href="audit.json">源数据核对</a> · <a href="site_prefix_screen.csv">补充站点筛选</a></p>
<p>扩大增量的设计单独使用新的 6,000 个确认顺序。输出分布为{long_text}。
<a href="larger_gain_trials.csv">完整逐次输出</a></p>
<h2>选参与确认如何分开</h2>
<p>第一轮比较不同外部 n、C₀、尾部质量 ε 和提升后的内部规模 N，包含不同的泊松尾质量、n 大于原表计数但超过校准上限的探索值，以及旧候选公式的参数。
第二轮围绕训练中较好的设置细搜 C₀ 并改变 η。两份原表均使用 96 个粗搜顺序、512 个新细搜顺序，每份原表分别有
{original['coarse_designs']['workbook_2013']}/{original['refined_designs']['workbook_2013']} 和
{original['coarse_designs']['raja3_fish']}/{original['refined_designs']['raja3_fish']} 个粗搜/细搜配置。
补充站点从 {data['roster']['site_year']:,} 个站点年度框和 {data['roster']['whole_site']:,} 个完整站点框中筛选。
满足稀有计数、预算及全表统计量筛选的 {data['eligible_screened']} 组进入前缀筛选，前六组进入完整公式训练。
所有最终参数先保存，再生成独立确认随机种子。训练命中率不计入确认分母。</p>
<p>每个确认顺序都实际产生了完整排列。用 256 位 Arb 向外取整包住系数和泊松权重，只有当省略前缀的全部质量不足以翻转 2% 分位数时才跳过。
另用原始完整前缀实现重跑 RAJA21 两个设计的全部 {audit['full_original_replays']:,} 个确认顺序，逐次得到相同输出。
命中概率下限采用单侧精确二项区间 Clopper–Pearson。五个单轮端点、两个批次端点及两个全参数上界各分配 0.001。
最后一个设计的两个增量阈值各分配 0.0005，全部端点合计风险为 0.01。
该同时置信水平衡量随机换序概率估计的误差。<a href="confirm_orders.py">确认代码</a> ·
<a href="validation_trials.csv">原表与区域实测</a> · <a href="site_validation_trials.csv">RAJA21 实测</a></p>
<h2>两份原表能否靠继续调参达到 95%</h2>
<p>对于 n&gt;D，根据两篇文稿的前缀分位数公式，Ŝ&gt;D 当且仅当泊松权重在有利前缀上的质量严格大于 0.98。
有利前缀要求至少有一个尺度满足 Σᵢ hⱼ(Nᵢ(t)) &gt; (1+δⱼ)D+δⱼN。任何合法参数均有 69.00628·N/(1+ln N)&lt;m。
较旧版本的 N=n。下面的上界允许两个版本的参数。</p>
<p>Excel 的所有 {proof['workbook_2013']['integer_sizes']:,} 个可能内部整数规模分为 55 个连续区间。
每区间用系数上界及左端修正量对整条序列逐前缀检查。
在 {proof['workbook_2013']['draws']} 个独立均匀排列中，只有 {proof['workbook_2013']['worst_potential']} 个连“存在某个可能有利的前缀”这个必要条件都未被排除。
对这一宽松事件做单侧二项上界，可得任何固定合法参数的单轮概率不高于 <b>{pct(proof['workbook_2013']['upper'])}</b>。</p>
<p>RAJA3 覆盖 N=99…225 的所有整数。每个前缀对所有 N、所有尺度向上包围，记录确定不会产生增量的前缀。
把泊松均值 μ∈[0,m] 划成宽度 4 的区间，ε&lt;1 还要求 μ&gt;69.006275·99/(1+ln 99)。
在每个均值区间，以两个端点概率质量的较小值作每个前缀权重的下界，原因是固定 t 时泊松质量对 μ 单峰。
再加上左端的不可用前缀尾质量下界。如果该和已达 0.02，区间内的每组参数都失败。
用 {proof['raja3_fish']['draws']:,} 个新排列统计每个区间的潜在成功数。可行均值区间中最大为
{proof['raja3_fish']['worst_potential']:,}，所有 {proof['raja3_fish']['mean_cells']} 个区间均预留并合校正额度。
对任何固定合法参数，单轮概率的置信上界为 <b>{pct(proof['raja3_fish']['upper'])}</b>。
这是基于新排列和全参数必要条件的统计上界，不是命中率的精确最优值。
<a href="upper.py">全参数检查程序</a> · <a href="all_parameter_cells.csv">逐区间审计</a></p>
<h2>使用同一组参数重复打乱</h2>
<p>固定参数和频数表，独立选 k 个随机顺序，取最大输出。如果单轮概率为 p，则批次至少一次命中的概率为 1−(1−p)ᵏ。
下表用独立单轮确认得到的 p 下限换算，并用另外的 1,200 组排列核对。短批次从事先限定的长批次按首次命中轮次精确还原。</p>
<div class="table"><table><thead><tr><th>原始数据</th><th>目标</th><th>每批最多打乱几次</th><th>推导出的批次概率下限</th>
<th>新批次中实际命中</th></tr></thead><tbody>{''.join(batches)}</tbody></table></div>
<p>直接预先锁定的长批次为 Excel 最多 64 次、RAJA3 最多 7 次，两个数据集各 1,200 个批次全部命中。
多次排列共用同一批鱼，只增加遇到有利顺序的机会。不同生物样本的覆盖率属于另外一个抽样问题。</p>
<h2>复现</h2><p>在本实验目录内使用上层 OSST 虚拟环境，依次执行以下脚本。确认协议中的熵和参数文件哈希保留以便复现。</p>
<pre>/home/snowy/OSST/.venv/bin/python tune.py
/home/snowy/OSST/.venv/bin/python confirm_orders.py
/home/snowy/OSST/.venv/bin/python upper.py
/home/snowy/OSST/.venv/bin/python sites.py
/home/snowy/OSST/.venv/bin/python larger_gain.py
/home/snowy/OSST/.venv/bin/python audit.py
/home/snowy/OSST/.venv/bin/python report.py</pre>
</main></html>"""
    (ROOT/"report.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    main()
