"""Render the audited results and the coverage argument into an offline document."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text())


def main():
    results = read("results.json")
    groups = results["groups"]
    audit = read("verification.json")
    source = read("source_audit.json")
    names = {"workbook_2013": "原始 Excel · Exmouth to Broome 2013",
             "raja3_fish": "RAJA3 · 2014 年 8 月 25 日 · 辐鳍鱼"}
    estimates, tests, searches, checks = [], [], [], []
    for key, g in groups.items():
        w = g["winner"]
        reference = source["confirmation"][key]
        estimates.append(f"<tr><th>{names[key]}</th><td>{g['m']:,}</td><td>{g['D']}</td>"
                         f"<td>{g['F1']}, {g['F2']}</td><td>{w['C0']}</td><td>{w['n']}</td>"
                         f"<td>{w['epsilon']:.10f}</td><td>{w['Q']}</td><td><b>{w['output']}</b></td>"
                         f"<td>+{w['output']-g['D']}</td></tr>")
        tests.append(f"<tr><th>{names[key]}</th><td>{g['alpha']}</td><td>{g['certified_cap']}</td>"
                     f"<td>{g['p_at_bound_minus_one']:.9g}</td><td>{g['p_at_bound']:.9g}</td></tr>")
        freq = "，".join(f"{k} 种有 {v} 次" for k,v in g["fixed_parameter_order_histogram"].items())
        searches.append(f"<li>{names[key]}使用 {g['order_trials']:,} 个完整顺序，另筛查 "
                        f"{g['additional_prefixes_screened']:,} 个随机前缀。总共调用全样本公式 "
                        f"{g['search_evaluations']:,} 次。固定所选参数后，另外 100 个普通随机顺序中，{freq}。</li>")
        checks.append(f"<tr><th>{names[key]}</th><td>{reference['comparison_period']}</td>"
                      f"<td>{reference['other_surveys']}</td><td>{reference['later_distinct']}</td>"
                      f"<td>{reference['shared_with_original']}</td><td>{reference['new_in_followup']}</td>"
                      f"<td>{reference['union_distinct']}</td></tr>")
    med = audit["paper_median_workbook"]
    test = audit["exact_null"]
    roster = source["roster_before_species_filter"]
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>全样本物种下界与 99% 同时覆盖</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;color:#19272a;max-width:1050px;margin:40px auto;padding:0 18px}}
h1,h2,h3{{line-height:1.25}}h2{{margin-top:2em}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}}
td,th{{padding:.45rem .55rem;text-align:right;border-bottom:1px solid #c8d4d4}}tr th:first-child{{text-align:left}}
thead{{background:#edf4f3}}a{{color:#105b62}}.math,pre{{background:#f1f5f4;padding:.65em 1em;overflow-x:auto}}
@media print{{body{{margin:0;font-size:11pt}}h2{{break-after:avoid}}tr{{break-inside:avoid}}}}</style>
<main><h1>全样本物种下界与 99% 同时覆盖</h1>
<p>在两个完整的真实频数表上，原论文的分位数输出都超过了原表的观察种数。99% 来自下文给参数选择增加的有限样本检验。原论文的单次成功率公式在这两个样本量上最多只能给非平凡分位数输出认证 131/196。</p>
<h2>实际输出</h2><div class="scroll"><table><thead><tr><th>数据口径</th><th>观测数</th><th>观察种数 D</th>
<th>单例、双例</th><th>C₀</th><th>n</th><th>ε</th><th>Q</th><th>最终 Ŝ</th><th>增量</th></tr></thead>
<tbody>{''.join(estimates)}</tbody></table></div>
<p>原始 Excel 行次按原调查表的双名口径保留。603 种当中有 {source['observed_species_by_source_class']['workbook_2013']['Reptilia']} 种标作爬行动物；
RAJA3 单独采用辐鳍鱼口径。</p>
<p>每次正式计算都使用全部记录，在两个案例中内部规模 N=n。旧文式（9）的分位数候选与新版式（11）的最终输出相同。
两篇论文的最终规则有所区别，旧文式（15）在这两份数据的所有可行参数下都选计数分支。样本量约束用 ε=C₀n/[(m−1/2)(1+ln n)] 精确满足。
<a href="../support_fixed_m_explicit_confidence.pdf">选择器论文</a> ·
<a href="../support_fixed_m_explicit_confidence%20(1).pdf">分位数论文</a></p>
<h2>99% 的适用条件与证明</h2>
<p>固定调查框和各框的采样规模。每个框内的 m 条个体观测服从同一物种分布并相互独立，框之间允许重叠。
S* 是该抽样分布中概率为正的物种数。研究覆盖的是原始频数表背后的抽样总体。区域年度汇总、鱼群和样带相关性都可能影响这一假设。</p>
<h3>1. 对一个候选真实种数做精确检验</h3>
<p>记 f₁、f₂ 分别为恰好看到一次、两次的物种数。在假设 S*=s≥D 下，固定所有出现至少三次的物种身份及次数。
剩余 A=s−D+f₁+f₂ 个潜在物种各有 0、1 或 2 条记录，总记录数 T=f₁+2f₂ 已固定。令 b 为其中有两条记录的物种数。
相应的单例、未观察数为 v=T−2b、u=A−T+b。</p>
<p>在剩余类别的抽样概率全部相等时，给定上述条件，b 的质量正比于</p>
<p class="math">w(b) = A! / [u! v! b! 2ᵇ]，其中 max(0,T−A) ≤ b ≤ ⌊T/2⌋。</p>
<p>对于任意正概率向量，将一个有 b 个双例的计数向量中任意两个单例 i、j 改成一个双例和一个零例。
两种方向的新向量质量与原质量之比分别为 pᵢ/(2pⱼ)、pⱼ/(2pᵢ)，其和至少为 1。
每个原向量有 v(v−1)/2 个无序单例对，每个目标向量有 (u+1)(b+1) 个逆向配对。所有变换保留已固定的条件。
双计数得任意分布的条件质量 M(b) 满足</p>
<p class="math">M(b+1)/M(b) ≥ v(v−1)/[2(u+1)(b+1)] = w(b+1)/w(b)。</p>
<p>因此 M(b)/w(b) 随 b 不减。两组质量归一化后，这个单调性使任意左尾在不等概率时都不超过等概率时的左尾。
故 p<sub>s</sub>=Σ<sub>b≤f₂</sub>w(b)/Σw(b) 是保守的精确条件 p 值。
在真实有限支持 s=S* 处有 P(p<sub>s</sub>≤a)≤a；对重物种的身份和次数取平均，结论仍然成立。</p>
<h3>2. 同时覆盖全部参数和顺序</h3>
<p>将 s 增加 1，公共支撑上的新旧权重比为 (A+1)/(A+1−T+b)，随 b 不增，新增的可行值只会出现在左端。
故 p<sub>s</sub> 随候选支持 s 不减。定义 B 为从 D 起第一个满足 p<sub>s</sub>&gt;a 的整数。
若 B&gt;S*，则真实 S* 被拒绝，所以 P(B&gt;S*)≤a。无限支持时任何有限 B 都满足上界。每次 p 值比较均用有理数完成。</p>
<p>源数据包含 {roster['surveys']:,} 个调查编号和 {roster['region_years']} 个项目、生态区、年份组合，在按物种筛选前计数。
对两种分组各分配 0.005 风险，每个框各覆盖全部有效双名和仅辐鳍鱼两个口径。每个框及口径的风险为 0.005/(2×框数)。
并合界给出至少 99% 的概率，使这些框上的 B 同时满足 B≤S*。</p>
<div class="scroll"><table><thead><tr><th>样本</th><th>分配给该框的风险</th><th>B</th><th>p(B−1)</th><th>p(B)</th></tr></thead>
<tbody>{''.join(tests)}</tbody></table></div>
<p>在 n≤B 中选择原公式确实输出 Ŝ=n 的配置。对任何入选配置，在同一覆盖事件上有
min(eff<sub>ε</sub>, n) ≤ n = Ŝ ≤ min(S*,n)。其中 eff<sub>ε</sub> 为覆盖至少 1−ε 观测概率所需的最少物种数。
这一推导同时允许搜索 C₀、n、ε、文件和顺序，无需假设不同打乱相互独立。一般输入可以保留可行的 n=1 兜底；预算不足时不出具该规则下的结果。
这一保证属于加上选参检验的流程。参数 n 本身限制了可报告的物种数，这个检验对严格外推起决定作用。</p>
<h2>顺序、复核与对照</h2><ul>{''.join(searches)}</ul>
<p>首个搜索顺序来自此前存档。精筛阶段按多元超几何分布抽取某个长度的前缀频数，然后分别均匀打乱前缀、后缀并拼成完整顺序。
筛查使用单个前缀统计量，入选结果再按整条序列重算全部前缀的泊松权重和 2% 分位数。因置信上限 B 只使用完整直方图，挑选顺序不会改变上述覆盖事件。
100 个额外打乱衡量固定参数的顺序敏感度。</p>
<p>独立验证使用 384 位 Arb 区间、显式切比雪夫系数和逐条出现次数，分别对每组入选顺序和一个新打乱顺序检查实际分位数两侧的累积质量。
小样本对照穷举了 {test['conditional_tail_exact_comparisons']:,} 个条件左尾，{test['exact_unconditional_calibrations']} 个无条件覆盖检查。
另用独立递推复核了 {test['recurrence_cells']:,} 个有理数 p 值及其单调性。
<a href="verification.json">数值证书</a></p>
<p>仅使用论文置信界的对照中，原 Excel 取 n=604、C₀=72，分成 {med['blocks']} 个不重叠块，每块 {med['per_block']:,} 条，
单个固定设计的中位数失败上界为 {med['pointwise_failure_upper']:.6f}，实际块中位数为 {med['median']}，加入全样本观察数后输出 {med['reported']}。
RAJA3 即使只尝试 n=99，单块也至少需要 {results['native_limits']['min_fish_block_for_any_gain']:,} 条，整表无法组成两个这样的块。</p>
<h2>用其他调查记录核对</h2>
<p>比较样本按日期和调查编号选择。区域取同项目、同生态区下一个实际开展调查的年份。
RAJA3 取同项目、同站点、从目标日期起最近的其他调查编号。比较记录全程未进入估计或参数选择。</p>
<div class="scroll"><table><thead><tr><th>样本</th><th>比较时段</th><th>其他调查数</th><th>比较样本种数</th>
<th>共有种数</th><th>原表未见</th><th>合并实见</th></tr></thead><tbody>{''.join(checks)}</tbody></table></div>
<p>跨年份比较说明该区域确实记录过更多物种。RAJA3 的原样带深 15 米，同日对照样带深 5 米。不同时间、样带或水深的物种组成可以变化，仅凭这些数据无法验证原调查抽样分布的精确真值，亦无法直接测出跨调查的 99% 覆盖率。
<a href="source_audit.json">源文件与调查编号</a> · <a href="later_species.csv">其他调查新增物种清单</a></p>
<h2>复现</h2>
<p>从当前目录运行以下命令，读取原始工作簿和 648 MB 调查 CSV，重新生成两组结果。所有比较都以完整样本的 D 为基准。</p>
<pre>/home/snowy/OSST/.venv/bin/python experiment.py
/home/snowy/OSST/.venv/bin/python verify.py
/home/snowy/OSST/.venv/bin/python report.py</pre>
<p><a href="protocol.json">选参规则</a> · <a href="experiment.py">搜索代码</a> · <a href="occupancy.py">精确检验</a>
 · <a href="verify.py">独立校验代码</a> · <a href="search.csv">逐次输出</a> · <a href="order_sensitivity.csv">100 次打乱明细</a></p>
</main></html>"""
    (ROOT/"report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
