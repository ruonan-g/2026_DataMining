# 情绪还是关注度：财联社电报新闻因子的构造、比较

“数据挖掘”课程期末大作业（小组项目，报告第四部分，可独立阅读）。

本仓库围绕一个收束性问题展开：**财联社公司电报新闻对股票未来收益的统计预测性信号，究竟主要来自“新闻说了什么”的情绪方向，还是“新闻被报道了多少”的关注强度？** 在修正信息时点后，代码并行构造情绪因子（透明金融词典 `LEX`、BGE 弱监督分类器 `CLS`）与关注度因子（`NAR` 系列），在同一活跃池、同一 2023–2026 公平窗口与同一交易费率下比较预测力、增量来源与经济留存，并保留旧 25 组原型与旧因子作为诊断对照。

> 研究定位：本文检验新闻文本特征与未来股票横截面收益之间的**预测性关联**，不声称因果识别，也不构成投资建议。所有图表与数值均由仓库内真实数据与代码生成；完整论述见 [研究报告](report/研究报告.docx)（Markdown 源稿：[report/研究报告.md](report/研究报告.md)）。

## 核心结论（真实运行结果）

- **情绪可测，但横截面预测力弱**：词典弱标签覆盖率 45.52%；BGE 弱监督分类器固定留出验证与弱标签一致率 **95.41%**（宏 F1 95.06%，多数类基线 63.05%，**不是人工准确率**）。在 2023–2026 公平窗口（871 个交易日）：`LEX_8` 的 h=1 RankIC 为 0.0052（t = 1.97），`CLS_8` 为 0.0028（t = 1.04），`CLS_daily` 仅 0.0001（h=5 略为负 −0.0001）；Fama–MacBeth 加入价格控制后，`CLS_5`、`LEX_8` 均不显著（`CLS_5` 仅在无价格控制的 S4 中显著：0.0082，t = 3.32）。
- **统计预测性证据明确偏向关注度**：`NAR_8 = −EMA_{0.8,0.2}(log(1+cnt))`，高值代表低关注；全样本（活跃池有效评估 1,112 日）1/5/10 日 RankIC 为 **0.0188 / 0.0289 / 0.0331**，NW t 为 **10.89 / 10.02 / 9.14**；2023–2026 公平窗口为 **0.0189 / 0.0284**（ICIR 0.332 / 0.468，NW t 9.31 / 8.21）；加入价格控制并与情绪因子同列后，h=1 FM 系数为 **0.0092**（t = 4.84）。`NAR_8` 与 `LEX_8`、`CLS_8` 的日度横截面相关仅 −0.102、−0.289，说明两者不是同一信号。
- **复核与选择边界**：代码/表格中 2025–2026（387 日）仍沿用“holdout/留出期”标签，但 δ=0.8 的选择参考过该窗口表现，因此它实质是选择后的**复核/稳健性窗口**，不是未触碰的独立确认集。留出期固定 `NAR_8/δ=0.8/h=1` 单假设置换检验（B = 1000，seed = 20261221）p ≈ **0.001**，但该检验**不是多重检验校正**；未对因子、持有期与 δ 的搜索做 White's Reality Check、Hansen SPA、Deflated Sharpe、Bonferroni/FDR 等整体校正。2026 年（144 日）`NAR_8` h=1 IC 降至 **0.0133**（t = 2.20），h=5/10 不再显著。
- **统一费率下，所有核心因子净超额收益为负**：按佣金双边 3bps、冲击滑点双边 8bps、印花税仅卖出（2023-08-28 前 10bps、当日起 5bps）计算，买入单边 11bps、卖出单边 21/16bps、完整往返 32/27bps，不含融券费，并按买、卖换手分别计费。
  - `NAR_8` 2023–2026：日频毛多空年化 **23.57%**（Sharpe 2.38），扣费后 **−57.83%**（Sharpe −5.81）；5 日分块毛多空 **15.11%**（Sharpe 1.53），扣费后 **−10.31%**（Sharpe −1.05），净多头超额 **−8.56%**。
  - 所有 10 个核心因子（4 个 NAR + 3 个 LEX + 3 个 CLS）的日频与 5 日分块净多头超额、净多空价差全部为负。换手较低的情绪因子亏损较小（`LEX_8` 5 日分块净多头超额 −9.82%、净多空 −21.56%；`CLS_5` 分别为 −5.92%、−10.68%），但 `LEX_8` 的 IC 仅 0.0052 且 FM 不显著、`CLS_5` 的 IC 仅 0.0019，不能因“亏得少”视为有效。
  - 结论应分两层：**统计预测性层面偏向关注度；经济可实现性层面两族因子均无正净超额，不能宣称存在可实施策略。**
- **事件研究**：词典弱正/弱负组事件日异常收益分别为 +0.8197% / −1.0886%，相差约 1.91 个百分点，但 k=1 起多数回落（k=1 +0.0071% / −0.1732%），差异主要集中在事件日，未见持续情绪漂移。

## 数据与样本边界

| 项目 | 数值 / 说明 |
|---|---|
| 原始新闻 | 2022-01-01 ~ 2026-12-08，5 个年度文件，236,384 行 |
| 处理后新闻 | `data/processed_data/` 1,624 个日频 CSV，236,384 行；`related_code` 非空 229,269 行（96.99%） |
| 建模样本 | 因仓库已有 BGE 句向量缓存为 220,544 行，截取 2022-01-01 ~ 2026-08-08；去重 2 行后 220,542 条，涉及 5,526 个代码 |
| 价格股票池 | `prices_all_a_qfq.csv`：4,605 只当前在市沪深 A 股，1,199 个交易日（2022-01-04 ~ 2026-12-15），缺失 4.38%；不含北交所与退市股（幸存者偏差） |
| 最终因子样本 | 价格池内且映射到信号区间：186,961 条新闻，176,344 个股票-交易日；信号区间 2022-01-04 ~ 2026-08-07（1,113 个交易日） |
| 活跃股票池 | 过去 5 个交易日内至少有一条映射新闻；日均 712.70 只（最少 50，最多 2,869） |
| 开发期 / 复核窗口 | 2022-01-04 ~ 2024-12-31（活跃池有效评估 725 日）/ 2025-01-01 ~ 2026-08-07（387 日；2025 年 243 日、2026 年 144 日） |
| 新闻时点 | 统一 T+1：无论发布自然日何时发布（盘前、盘中或盘后），均计入严格晚于该发布自然日的第一个交易日；去重后样本 220,542 条全部计入下一交易日，其中 97 条映射到信号区间外（价格池内 82 条）；样本中 92.96% 发布于 15:00 及以后 |
| 2026 样本 | 处理后 29,744 行，映射后 29,442 行；缓存截止并去重后样本 20,716 行，落入价格池与信号区间 17,521 行 |

**已知样本局限**：价格池只覆盖当前在市股票，存在幸存者偏差；缺少时点一致的行业、市值、换手率等控制变量；上游单代码映射规则未做人工核验。上述局限在报告第 6 节展开。

## 方法概览

1. **时点**：`map_trade_date` 按统一 T+1 规则（严格晚于发布自然日的第一个交易日）将新闻映射到可交易交易日。
2. **透明金融词典与弱标签**：`sentiment.py` 含 211 个正面短语、173 个负面短语（权重 1/2，最长匹配优先，含“终止减持”“未亏损”等显式否定式）。净分达到 ±2 且无反向命中时生成 ±1 弱标签，否则弃权；弱标签覆盖 45.52%（弱正 66,291、弱负 34,073）。
3. **BGE 弱监督情绪分类器**：用已有 `BAAI/bge-small-zh-v1.5` 512 维句向量做 `LogisticRegression(C=1.0, solver="liblinear", max_iter=300)`，逐年 walk-forward 生成 2023–2026 样本外 `cls_score`（2022 年无历史训练集，记缺失）。固定留出（≤2024 训练、2025–2026 评估）与弱标签一致率 95.41%、宏 F1 0.9506。
4. **因子体系**（均保存在 `factor_panel.npz`）：
   - 主关注度因子 `NAR_8 = −EMA_{0.8, 0.2}(log(1 + cnt))`，`cnt` 为股票-交易日映射新闻条数；数值越高代表近期新闻关注度越低（Q5 为低关注组，Q1 为高关注组）。
   - 关注度变体：`NAR_binary`、`NAR_5`、`NAR_daily`、`ATT_8`。
   - 情绪因子：`LEX_daily/5/8`、`CLS_daily/5/8`（分别做日度和及 δ=0.5/0.8 EMA）。
5. **评估指标与统计口径**：RankIC（Spearman）、ICIR（均值/标准差，**未年化**）、naive t、Newey–West HAC t（滞后 `max(h,1)`）、正 IC 比例、等数量五分组收益与 Q5−Q1；2023–2026 Fama–MacBeth 横截面百分位秩回归（价格控制：`ret1/ret5/ret20/vol20/logp`，871 日）；条件分组；事件研究（事件日 0~10 日等权市场调整异常收益）；日频（252）与 5 日分块（252/5）等权组合。组合报告年化收益、年化波动、Sharpe（无风险利率按 0）、最大回撤、平均换手与成本。
6. **统一交易费率（`src/config.py`、`src/evaluation.py`）**：
   - 佣金买卖双边各 3bps；冲击滑点买卖双边各 8bps；印花税仅卖出，2023-08-28 前 10bps、当日起 5bps（按调仓日 `calendar[t]` 判断）。
   - 买入单边 11bps；卖出单边 21bps（前）/16bps（后）；完整一买一卖 32bps（前）/27bps（后）；**不含融券费**。
   - 每期换手拆分为买入换手与卖出换手：初始建仓只计买入（空头开仓只计卖出），满仓调仓买卖相等；多空价差扣两腿成本，多头与多头超额只扣多头腿成本；空头开仓按卖出、平空按买入计费。
7. **公平窗口与组合评分卡**：2023–2026（871 日，日频 871 期、5 日分块 174 期）是唯一所有核心因子均有值的窗口；`factor_scorecard_2023_2026.csv` 为 14 个因子统一报告 IC/ICIR、毛/净年化多头超额与 Sharpe、平均成本等；`factor_cross_corr.csv` 报告日度横截面相关。

## 快速运行

环境：Python 3.10.22，核心依赖见 [requirements.txt](requirements.txt)（numpy 1.26.4、pandas 2.2.2、scipy 1.13.0、scikit-learn 1.4.2、matplotlib 3.10.9）。正式流程直接使用仓库已有缓存，无需重装 `sentence-transformers`/`levistock`。

```bash
# 一键运行全部阶段（最近一次完整运行 2026-12-24：总耗时 278.4s；audit 8.6s / factors 64.2s / eval 199.8s / event 1.3s / figures 4.5s；随机器负载波动；日志追加到 data/results/run_log.txt）
python src/run_all.py

# 或按阶段运行
python src/run_all.py audit     # 数据审计
python src/run_all.py factors   # 旧原型诊断 + 弱监督情绪得分 + 因子面板
python src/run_all.py eval      # 因子比较、时点审计、主因子评估、FM、组合、评分卡等
python src/run_all.py event     # 事件研究
python src/run_all.py figures   # 生成 10 张正式报告图
```

兼容入口：`python src/calculate_factor.py` 等价于 factors 阶段；`python src/backtest.py` 等价于 eval 阶段。各模块也可独立运行：`python src/data_audit.py`、`python src/factor_model.py`、`python src/evaluation.py`、`python src/event_study.py`、`python src/make_figures.py`。

### 可选的数据更新（会覆盖或重建缓存，谨慎运行）

```bash
# 重新抓取财联社电报（需要 levistock；写入 data/rawdata/{year}财联社历史新闻.csv）
python src/get_news.py

# 重新清洗/映射（默认处理 2022-2026；会重写 data/processed_data/）
python src/readnprocess_data.py

# 重建 BGE 句向量与旧原型缓存（需要 sentence-transformers + torch；较慢）
python src/embed_news.py --force
```

注意：若重建 `processed_data` 或句向量缓存，必须保证两者来自同一批新闻；`load_news_with_embeddings()` 会校验行数一致。当前报告结果全部来自未改动的原始新闻与已有缓存。

## 目录结构

```text
├── README.md
├── requirements.txt
├── archive/original_v1/            # 优化前原始代码与 README（只读归档，不纳入白名单）
├── docs/
│   ├── 程序设计说明.md              # 程序文档：架构、模块、关键公式、运行方式
│   ├── 修改说明.md                  # 旧版问题 → 修改 → 真实数据证据
│   ├── 数据字典.md                  # 原始/处理/缓存/因子/结果表字段说明
│   └── 录屏脚本.md                  # 运行视频分镜与旁白脚本
├── report/
│   ├── 研究报告.md                  # 报告 Markdown 源稿
│   └── 研究报告.docx                # 提交用 Word 版（封面/目录/图表/参考文献）
├── src/
│   ├── config.py                   # 路径、样本边界、费率与实验参数
│   ├── data_utils.py               # 读取、去重对齐、交易日映射、矩阵/EMA/前向收益
│   ├── data_audit.py               # 数据审计
│   ├── sentiment.py                # 金融词典与弱标签规则
│   ├── legacy_prototype.py         # 旧 25 组原型（仅诊断对照）
│   ├── factor_model.py             # 正式因子构造与弱监督模型
│   ├── evaluation.py               # IC/FM/组合/评分卡/相关/安慰剂等评估
│   ├── event_study.py              # 事件窗口异常收益
│   ├── make_figures.py             # 正式报告图 1~10
│   ├── run_all.py                  # 一键流水线 + 日志
│   ├── embed_news.py               # 可选：重建 BGE 缓存
│   ├── get_news.py                 # 可选：财联社抓取（路径/重试已修）
│   ├── readnprocess_data.py        # 可选：清洗映射（默认年份已修）
│   ├── calculate_factor.py         # 兼容入口 → factor_model
│   └── backtest.py                 # 兼容入口 → evaluation
└── data/
    ├── rawdata/                    # 5 个年度原始新闻 CSV + 股票代码.csv
    ├── processed_data/             # 1,624 个日频处理后 CSV
    ├── factor/                     # 旧版 1,681 个日频因子 CSV（仅 LEGACY 对照）
    ├── cache/                      # BGE 句向量、旧原型字典向量、价格缓存（前复权）
    ├── factor_v2/                  # 新因子面板、新闻级得分、元数据
    └── results/
        ├── run_log.txt             # 最近一次完整运行日志
        ├── tables/                 # 25 张结果 CSV
        └── figures/                # 10 张正式报告图 PNG + 3 张前期诊断图留存
```

## 结果文件索引

- **审计**：`data_audit_summary.csv`、`news_by_year.csv`、`stock_day_article_dist.csv`、`daily_market_news.csv`
- **旧原型/时序/情绪模型**：`prototype_diagnostics.csv`、`prototype_pair_cosines.csv`、`legacy_timing_audit.csv`、`weak_label_counts.csv`、`sentiment_model_validation.csv`
- **因子比较与评分卡**：`factor_scorecard_2023_2026.csv`（14 因子：IC/ICIR、毛净收益、Sharpe、成本等）、`factor_cross_corr.csv`（日度横截面 Spearman 相关）、`factor_comparison_2023_2026.csv`（逐因子逐持有期明细）、`factor_control_corr.csv`
- **NAR 主结果与稳健性**：`nar_main_periods.csv`、`nar_quintiles.csv`、`conditional_quintiles.csv`、`decay_sensitivity.csv`、`robustness_tests.csv`、`fama_macbeth.csv`、`placebo_test.csv`
- **组合回测**：`portfolio_daily_summary.csv`、`portfolio_daily_timeseries.csv`、`portfolio_blocks_summary.csv`、`portfolio_blocks_timeseries.csv`（长表，含 `factor`、`window`、`frequency`、`strategy` 等字段；`NAR_8` 覆盖 4 个窗口，全部核心因子覆盖 2023–2026）
- **事件研究**：`event_study.csv`
- **图**：`data/results/figures/` 下 10 张正式图：`fig01_data_overview.png`、`fig02_factor_ic_comparison.png`、`fig03_factor_portfolio_scorecard.png`、`fig04_fama_macbeth.png`、`fig05_nar_quintiles.png`、`fig06_cumulative_spreads.png`、`fig07_decay_sensitivity.png`、`fig08_event_study.png`、`fig09_nar_yearly.png`、`fig10_robustness.png`；同目录另保留 3 张前期诊断图（`fig02_prototype_diagnostics.png`、`fig03_legacy_vs_corrected.png`、`fig04_factor_comparison.png`），不参与当前制图脚本。

## 相对旧版的主要修改（理由详见 [docs/修改说明.md](docs/修改说明.md)）

1. **修正前视偏差**：旧版把 15:00 后新闻按自然日计入当日因子，约 92.96% 的新闻存在时点错配；现按统一 T+1 规则映射交易日（与小组其他部分一致），并在交易日历上递推。
2. **旧 25 组原型降级为诊断对照**：正负原型高度相似（均值余弦 0.8415），方向轴投影得分右偏；不再作为正式情绪测度。
3. **建立可验证的情绪测量**：透明词典弱标签 + BGE 弱监督分类器，逐年 walk-forward，明确区分“弱标签一致率”与“真实情绪准确率”。
4. **研究定位改为情绪因子与关注度因子的并列比较**：不再以“优化旧原型”为主线，而是完整构造 `NAR` 族与 `LEX/CLS` 族，在同一数据、窗口与口径下回答收益来源问题。
5. **统一回测费率与指标**：每个因子在 2023–2026 评分卡中至少报告 RankIC、ICIR、年化超额收益与 Sharpe；组合按买卖分边换手计费，买入 11bps、卖出 21/16bps、往返 32/27bps，不含融券费。所有核心因子净超额为负的结果已在报告与图表中如实呈现。
6. **修正工程问题**：`readnprocess_data.py` 原先默认只处理 2026 年；`get_news.py` 原使用相对路径且无重试；`LEGACY` 读取时缺失填 0；去重同步句向量；统一配置与日志；保留旧代码并在新目录输出，避免覆盖旧结果。

## 已知限制与使用提醒

- **非因果**：全部结果为预测性关联；未使用断点、工具变量、双重差分或外生冲击设计。
- **多重检验与窗口复用**：δ=0.8 的选择参考了全样本与 2025–2026 表现；2025–2026 是选择后的复核窗口而非未触碰的独立确认集；安慰剂 p≈0.001 仅针对固定 `NAR_8/δ=0.8/h=1` 单一假设，不是多重检验校正。
- **回测理想化**：未建模融券费率、涨跌停无法成交、停牌、券源约束、冲击非线性、容量与最小变动价位；A 股做空受限，而全样本毛多空收益中空头腿贡献较大（日频毛空头腿年化 +15.25%），多空结果尤其不能当作可实现收益。
- **弱标签不是人工标注**：95.41% 是与词典弱标签的一致率，不是真实情绪识别准确率。
- **报告 Word 版**：`report/研究报告.docx` 需在 Word 中打开时更新目录页码，并填写封面成员/学号与附录 A.4 分工表；未做页面渲染或逐页目视检查。

## 引用

报告引用文献均经检索核对，完整列表见报告“参考文献”。主要参考：Tetlock (2007, 2008, 2011)、Antweiler & Frank (2004)、Loughran & McDonald (2011)、Heston & Sinha (2017)、Da, Engelberg & Gao (2011)、Fang & Peress (2009)、Barber & Odean (2008)、Barberis, Shleifer & Vishny (1998)、Jegadeesh & Titman (1993)、Shiller (2017)、Bybee et al. (2024)、Glasserman & Mamaysky (2019)、Xiao et al. (2023)、Newey & West (1987)、Fama & MacBeth (1973) 以及华泰证券金融工程研究团队（2020）的舆情因子与 BERT 分类模型报告。
