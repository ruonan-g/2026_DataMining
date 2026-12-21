# 从语义嵌入到关注度信号：基于财联社电报的新闻因子构造、时点修正与实证检验

南京大学“数据挖掘”课程期末大作业（小组项目）。本仓库在原有财联社电报新闻因子原型的基础上，修正了时点对齐与评估口径，补充了透明词典弱标签、BGE 弱监督情绪分类器、关注度反转因子（NAR）、Fama–MacBeth 回归、事件研究、组合回测与稳健性检验，并保留旧版结果用于对照诊断。

> 研究定位：本文检验新闻文本特征与未来股票横截面收益之间的**预测性关联**，不声称因果识别。所有图表与数值均由仓库内真实数据与代码生成；完整论述见 [研究报告](report/研究报告.docx)（Markdown 源稿：[report/研究报告.md](report/研究报告.md)）。

## 核心结论（真实运行结果）

- **旧版原型存在结构性缺陷**：25 组正负原型质心余弦均值 **0.8415**，17/25 组超过 0.8（最高 0.9547，第 1 组业绩类）；全样本旧原型得分为正的比例 **68.51%**，词典弱标签为负的新闻中仍有 **12.59%** 被判为正。修正时点后，原型因子 1 日 RankIC 仅 **0.0018**（NW t = 0.88），无法提供稳健定价信息。
- **旧版“显著”主要来自前视偏差**：样本中 **92.96%** 的新闻发布于 15:00 及以后；旧流程按自然日直接计入当日因子，与当日收盘价买入并赚取未来收益的回测口径不一致。旧因子原样 1 日 RankIC 为 0.0110（t = 5.37），滞后 1 个交易日后降至 0.0023（t = 1.11），全价格池滞后 1 日后为负（−0.0029，t = −1.70）。
- **情绪因子与关注度因子分离**：BGE 弱监督分类器样本外与词典弱标签一致率约 95%–97%，但情绪因子在 2023–2026 的稳健 RankIC 接近 0。真正稳健的是**新闻关注度反转因子 NAR_8**：
  - 全样本（1,113 个交易日，活跃池）：1/5/10 日 RankIC 分别为 **0.0192 / 0.0293 / 0.0335**，NW t 为 **11.11 / 10.19 / 9.30**，Q5−Q1 为 **0.0971% / 0.3529% / 0.5267%**；
  - 复核窗口 2025–2026（387 日，代码/表格沿用“留出期”标签）：1/5/10 日 RankIC 为 **0.0179 / 0.0271 / 0.0324**，NW t 为 **5.31 / 4.73 / 4.60**；但 δ=0.8 的选择参考过该窗口表现，因此 2025–2026 只能视为选择后的复核/稳健性窗口，不是未触碰的独立确认集；
  - 2023–2026 加入价格类控制变量后的 Fama–MacBeth 系数仍显著（1 日 0.0094，t = 5.60），而情绪因子 CLS_5、LEX_8 不再显著；
  - 留出期 1 日 IC 单假设置换检验（B = 1000，固定 NAR_8/δ=0.8/h=1）双侧 p ≈ **0.001**；该检验不是多重检验校正，未对因子、持有期与 δ 的搜索做 White's Reality Check、Deflated Sharpe、Bonferroni/FDR 等整体校正。
- **经济意义受成本与样本期约束**：日频等权多空组合全样本毛收益年化 **24.47%**（Sharpe 2.59，MDD −12.61%），但 10 bps 单边成本下为 **−4.59%**；改为 5 日分块调仓后（多头/空头换手分别记录，多头只扣多头换手），全样本多空毛收益年化 **20.45%**，10 bps 成本后 **11.33%**（Sharpe 1.16），复核期 10 bps 后仅 **3.60%**（Sharpe 0.27）；5 日分块多头扣 10 bps 后全样本绝对收益 **3.81%**、相对活跃池超额 **1.43%**，复核期 **13.27%** 与 **2.31%**，但开发期超额为 **−0.90%**，20 bps 下全样本与复核期超额分别转为 **−3.59%** 与 **−2.73%**。毛收益是理想化上限，净超额薄且跨期不稳，不能直接视为可投资业绩。
- **事件窗口**：词典正面/负面弱标签组的事件日异常收益差约 1.95 个百分点，但差异主要集中在第 0 日，随后明显回落，未见持续情绪漂移。

## 数据与样本边界

| 项目 | 数值 / 说明 |
|---|---|
| 原始新闻 | 2022-01-01 ~ 2026-12-08，5 个年度文件，236,384 行 |
| 处理后新闻 | `data/processed_data/` 1,624 个日频 CSV，236,384 行；`related_code` 非空 229,269 行（96.99%） |
| 建模样本 | 因仓库已有 BGE 句向量缓存为 220,544 行，样本截取 2022-01-01 ~ 2026-08-08；去重 2 行后 220,542 条，涉及 5,526 个代码 |
| 价格股票池 | `prices_all_a_qfq.csv`：4,605 只当前在市沪深 A 股，1,199 个交易日（2022-01-04 ~ 2026-12-15），缺失 4.38% |
| 最终因子样本 | 价格池内且映射到信号区间：186,963 条新闻，176,326 个股票-交易日；信号区间 2022-01-04 ~ 2026-08-07（1,113 个交易日） |
| 活跃股票池 | 过去 5 个交易日内至少有一条映射新闻；日均 712.61 只（最少 91，最多 2,903） |
| 开发期 / 留出期（复核窗口） | 2022-01-04 ~ 2024-12-31（726 日）/ 2025-01-01 ~ 2026-08-07（387 日）；2026 年只有 144 个交易日；δ=0.8 的选择参考过 2025–2026 表现，故该窗口按复核/稳健性窗口解读 |
| 新闻时点 | 交易日 15:00 前计当日，15:00 及以后或非交易日计下一交易日；样本中 15,002 条计当日、205,540 条计下一交易日，94 条落在信号区间外被剔除 |

**已知样本局限**：价格缓存只覆盖当前在市沪深 A 股，不含已退市股票与北交所，存在幸存者偏差；历史股票代码表约 6,044 个代码，与 4,605 个价格列不一致；缺少时点一致的行业、市值等控制变量。上述局限在报告第 6 节展开。

## 方法概览

1. **时点修正**：`map_trade_date` 按 15:00 规则将新闻映射到可交易交易日；因子只在交易日历上递推，不再按自然日混合聚合。
2. **旧原型诊断与归档**：`legacy_prototype.py` 保留旧 25 组原型模板与打分函数，仅供 `factor_model.py` 复算诊断；旧代码完整保存在 `archive/original_v1/`。
3. **透明金融词典与弱标签**：`sentiment.py` 含 211 个正面短语、173 个负面短语（权重 1/2，最长匹配优先，含“终止减持”“未亏损”等显式否定式）。净分达到 ±2 且无反向命中时生成 ±1 弱标签，否则弃权；弱标签覆盖约 42.7%–49.6%。
4. **BGE 弱监督情绪分类器**：用已有 `BAAI/bge-small-zh-v1.5` 512 维句向量做 `LogisticRegression(C=1.0, solver="liblinear", max_iter=300)`，逐年 walk-forward 生成 2023–2026 样本外 `cls_score`（2022 年无历史训练集，记缺失）。固定留出（≤2024 训练、2025–2026 评估）与弱标签一致率 95.41%、macro-F1 0.9506。**该指标是弱标签一致率，不是人工标注准确率。**
5. **因子体系**（均以 `factor_panel.npz` 保存）：
   - 主因子 `NAR_8 = -EMA_{0.8, 0.2}(log(1 + cnt))`，其中 `cnt` 为股票-交易日映射新闻条数；数值越高代表近期新闻关注度越低（Q5 为低关注度组，Q1 为高关注度组）。
   - 稳健性/对照：`NAR_binary`、`NAR_5`、`NAR_daily`、`ATT_8`、`LEX_daily/5/8`、`CLS_daily/5/8`、`PROTO_corr_daily/ema31/ema5`、`LEGACY`（旧版直接落盘因子）。
6. **评估体系**：RankIC（Spearman）、ICIR（均值/标准差，未年化）、naive t、Newey–West HAC t（滞后 max(h, 1)）、正 IC 比例、等数量五分组收益与 Q5−Q1；2023–2026 Fama–MacBeth 横截面 rank 回归（价格控制：`ret1/ret5/ret20/vol20/logp`）；条件分组；事件研究（事件日 0~10 日异常收益）；日频与 5 日分块组合（0/5/10/20 bps；5 日分块分别记录 `turnover_long`/`turnover_short`/`turnover_total`，多空价差按总换手扣成本，多头与多头超额只按多头换手扣成本）；留出期（复核期）单假设置换检验（固定 NAR_8/δ=0.8/h=1，B = 1000，seed = 20261221；不是多重检验校正）。

## 快速运行

环境：Python 3.10.22，核心依赖见 [requirements.txt](requirements.txt)（numpy 1.26.4、pandas 2.2.2、scipy 1.13.0、scikit-learn 1.4.2、matplotlib 3.10.9）。正式流程直接使用仓库已有缓存，无需重装 `sentence-transformers`/`levistock`。

```bash
# 一键运行全部阶段（约 4–5 分钟；本机最近一次完整运行 276.6 秒，随负载波动），日志追加到 data/results/run_log.txt
python src/run_all.py

# 或按阶段运行
python src/run_all.py audit     # 数据审计
python src/run_all.py factors   # 旧原型诊断 + 弱监督情绪得分 + 因子面板
python src/run_all.py eval      # 因子比较、时点审计、主因子评估、FM、组合、安慰剂等
python src/run_all.py event     # 事件研究
python src/run_all.py figures   # 生成 10 张报告图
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
├── archive/original_v1/            # 优化前原始代码与 README（只读归档）
├── docs/
│   ├── 程序设计说明.md              # 程序文档：架构、模块、关键公式、运行方式
│   ├── 修改说明.md                  # 旧版问题 → 修改 → 真实数据证据
│   ├── 数据字典.md                  # 原始/处理/缓存/因子/结果表字段说明
│   └── 录屏脚本.md                  # 运行视频分镜与旁白脚本
├── report/
│   ├── 研究报告.md                  # 报告 Markdown 源稿
│   └── 研究报告.docx                # 提交用 Word 版（封面/目录/图表/参考文献）
├── src/
│   ├── config.py                   # 路径、样本边界与实验参数
│   ├── data_utils.py               # 读取、去重对齐、交易日映射、矩阵/EMA/前向收益
│   ├── data_audit.py               # 数据审计
│   ├── sentiment.py                # 金融词典与弱标签规则
│   ├── legacy_prototype.py         # 旧 25 组原型（仅诊断对照）
│   ├── factor_model.py             # 正式因子构造与弱监督模型
│   ├── evaluation.py               # IC/FM/事件无关的因子评估、组合、安慰剂
│   ├── event_study.py              # 事件窗口异常收益
│   ├── make_figures.py             # 报告图 1~10
│   ├── run_all.py                  # 一键流水线 + 日志
│   ├── embed_news.py               # 可选：重建 BGE 缓存
│   ├── get_news.py                 # 可选：财联社抓取（路径/重试已修）
│   ├── readnprocess_data.py        # 可选：清洗映射（默认年份已修）
│   ├── calculate_factor.py         # 兼容入口 → factor_model
│   └── backtest.py                 # 兼容入口 → evaluation
└── data/
    ├── rawdata/                    # 5 个年度原始新闻 CSV + 股票代码.csv
    ├── processed_data/             # 1,624 个日频处理后 CSV
    ├── factor/                     # 旧版 1,681 个日频因子 CSV（仅对照）
    ├── cache/                      # 句向量、旧原型向量、价格缓存（前复权）
    ├── factor_v2/                  # 新因子面板、新闻级得分、元数据
    └── results/
        ├── run_log.txt             # 最近一次完整运行日志
        ├── tables/                 # 23 张结果 CSV
        └── figures/                # 10 张报告图 PNG
```

## 结果文件索引

- **审计**：`data_audit_summary.csv`、`news_by_year.csv`、`stock_day_article_dist.csv`、`daily_market_news.csv`
- **旧原型/时序/情绪模型**：`prototype_diagnostics.csv`、`prototype_pair_cosines.csv`、`legacy_timing_audit.csv`、`weak_label_counts.csv`、`sentiment_model_validation.csv`
- **因子比较与主结果**：`factor_comparison_2023_2026.csv`、`nar_main_periods.csv`、`nar_quintiles.csv`、`conditional_quintiles.csv`、`decay_sensitivity.csv`、`robustness_tests.csv`、`factor_control_corr.csv`、`fama_macbeth.csv`
- **组合与检验**：`portfolio_daily_summary.csv`、`portfolio_daily_timeseries.csv`、`portfolio_blocks_summary.csv`、`portfolio_blocks_timeseries.csv`、`placebo_test.csv`
- **事件研究**：`event_study.csv`
- **图**：`data/results/figures/fig01_data_overview.png` ~ `fig10_robustness.png`

## 相对旧版的主要修改（理由详见 [docs/修改说明.md](docs/修改说明.md)）

1. **修正前视偏差**：旧版把 15:00 后新闻按自然日计入当日因子，约 92.96% 的新闻存在时点错配；现按 15:00 规则映射交易日，并在交易日历上递推。
2. **旧 25 组原型降级为诊断对照**：正负原型高度相似（均值余弦 0.8415），方向轴投影得分右偏；不再作为正式因子。
3. **建立可验证的情绪测量**：透明词典弱标签 + BGE 弱监督分类器，逐年 walk-forward，明确区分“弱标签一致率”与“真实情绪准确率”。
4. **把“情绪”与“关注度”拆开检验**：发现稳健信号来自新闻关注度（NAR），而非情绪方向；情绪因子在加入价格控制后不显著。
5. **修正评估口径**：动态活跃股票池 + 全价格池稳健性、Newey–West HAC、Fama–MacBeth 控制、事件研究、日频/5 日分块组合、换手成本、安慰剂、衰减敏感性；不再只看毛收益 IC。修正早期版本中 5 日分块多头/多头超额误按总换手扣成本的问题（分别改用 `to_long`，`avg_TO_long`/`avg_TO_short` 输出；多空价差与日频结果不变）；并在报告与文档中披露 δ=0.8 选择参考过留出期、2025–2026 仅作复核窗口，以及单假设置换检验未做多重检验校正的边界。
6. **修正工程问题**：`readnprocess_data.py` 原先默认只处理 2026 年；`get_news.py` 原使用相对路径且无重试；`LEGACY` 读取时缺失填 0；去重同步句向量；统一配置与日志；保留旧代码并在新目录输出，避免覆盖旧结果。

## 引用

报告引用文献均经检索核对，完整列表见报告“参考文献”。主要参考：Tetlock (2007, 2008, 2011)、Antweiler & Frank (2004)、Loughran & McDonald (2011)、Heston & Sinha (2017)、Da, Engelberg & Gao (2011)、Fang & Peress (2009)、Barber & Odean (2008)、Barberis, Shleifer & Vishny (1998)、Jegadeesh & Titman (1993)、Shiller (2017)、Bybee et al. (2024)、Glasserman & Mamaysky (2019)、Xiao et al. (2023)、Newey & West (1987)、Fama & MacBeth (1973) 以及华泰证券金融工程研究团队（2020）的舆情因子与 BERT 分类模型报告。
