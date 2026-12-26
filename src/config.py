"""项目级路径与实验参数。

所有模块共用该配置，保证样本区间、评估窗口和随机种子一致：
- 新闻样本：2022-01-01 ~ 2026-08-08 23:59:59（与仓库已有的 BGE 句向量缓存对齐）；
- 信号区间：2022-01-04 ~ 2026-08-07（A 股交易日）；
- 前向收益采用开盘到开盘口径：fwd_h[t] = open[t+h]/open[t] - 1，t 日开盘买入、t+h 日开盘卖出/换仓；
  完整开盘价缓存截至 2026-12-15，因此信号区间尾部也有完整 1/5/10 日前向收益；
- 2022-01-04 ~ 2024-12-31 为开发期（dev），2025-01-01 ~ 2026-08-07 为留出期（holdout；代码/表格沿用该标签，但 δ=0.8 的选择参考过该窗口表现，实际按复核/稳健性窗口而非未触碰独立确认集解读）。
- 5 日分块多头与多头超额成本按买入、卖出换手分别乘以对应费率后扣除；多空价差同时扣除多头与空头两腿成本。
- 统一费率（不含融券费）：佣金双边各 3bps，冲击滑点双边各 8bps，印花税仅卖出单边征收（2023-08-28 前 10bps、当日起 5bps）。据此买入单边 11bps；卖出单边 2023-08-28 前 21bps、当日起 16bps；完整一买一卖合计 32bps / 27bps。
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "rawdata"
PROCESSED_DIR = DATA_DIR / "processed_data"
CACHE_DIR = DATA_DIR / "cache"
LEGACY_FACTOR_DIR = DATA_DIR / "factor"
FACTOR_V2_DIR = DATA_DIR / "factor_v2"
RESULTS_DIR = DATA_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

PRICE_CACHE = CACHE_DIR / "prices_all_a_qfq.csv"
OPEN_PRICE_CACHE = CACHE_DIR / "prices_all_a_qfq_open.csv"
NEWS_EMBED_CACHE = CACHE_DIR / "news_embeddings.npy"
PROTO_EMBED_CACHE = CACHE_DIR / "dict_proto_embeddings.npy"

# 新闻样本边界（含首尾）
NEWS_SAMPLE_START = "2022-01-01 00:00:00"
NEWS_SAMPLE_END = "2026-08-08 23:59:59"
# 信号与评估的交易日边界
SIGNAL_START = "2022-01-04"
SIGNAL_END = "2026-08-07"
DEV_END = "2024-12-31"
HOLDOUT_START = "2025-01-01"

# 评估参数
HORIZONS = (1, 5, 10)
QUANTILES = 5
ACTIVE_LOOKBACK = 5      # 过去 5 个交易日内有至少一条映射新闻
MIN_STOCKS = 50          # 单日横截面最少股票数
FM_MIN_STOCKS = 80       # Fama-MacBeth 单日最少股票数

# 因子参数（写死在主因子中；衰减系数在敏感性分析中遍历）
NAR_DECAY = 0.8
NAR_GAIN = 0.2
LEX_DECAY = 0.8
CLS_DECAY_SHORT = 0.5
CLS_DECAY_LONG = 0.8

# 弱监督模型参数
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
LOGIT_C = 1.0
LOGIT_MAX_ITER = 300
WEAK_LABEL_THRESHOLD = 2
OOS_START_YEAR = 2023   # 2022 年没有历史训练集，分类器得分留空

# 回测与检验参数
BLOCK_DAYS = 5
PLACEBO_B = 1000
PLACEBO_SEED = 20261221

# 统一交易成本（用户给定的费率表；不含融券费）
COMMISSION_BPS = 3.0              # 佣金：买卖双边各 3bps
SLIPPAGE_BPS = 8.0                # 冲击滑点：买卖双边各 8bps
STAMP_DUTY_BPS_BEFORE = 10.0      # 印花税：仅卖出单边，2023-08-28 前 10bps
STAMP_DUTY_BPS_AFTER = 5.0        # 印花税：仅卖出单边，2023-08-28 起 5bps
STAMP_DUTY_SWITCH_DATE = "2023-08-28"
BUY_COST_BPS = COMMISSION_BPS + SLIPPAGE_BPS                              # 11bps
SELL_COST_BPS_BEFORE = COMMISSION_BPS + SLIPPAGE_BPS + STAMP_DUTY_BPS_BEFORE  # 21bps
SELL_COST_BPS_AFTER = COMMISSION_BPS + SLIPPAGE_BPS + STAMP_DUTY_BPS_AFTER    # 16bps

# 因子分组（主比较为情绪因子 vs 关注度因子；旧版因子仅作诊断对照）
ATTENTION_FACTORS = ("NAR_8", "NAR_binary", "NAR_5", "NAR_daily")
SENTIMENT_LEX_FACTORS = ("LEX_daily", "LEX_5", "LEX_8")
SENTIMENT_CLS_FACTORS = ("CLS_daily", "CLS_5", "CLS_8")
CORE_FACTORS = ATTENTION_FACTORS + SENTIMENT_LEX_FACTORS + SENTIMENT_CLS_FACTORS
LEGACY_CONTROL_FACTORS = ("LEGACY", "LEGACY_lag1", "PROTO_corr_ema31", "PROTO_corr_ema5")
ALL_SCORECARD_FACTORS = CORE_FACTORS + LEGACY_CONTROL_FACTORS

FACTOR_GROUP = {
    **{f: "attention" for f in ATTENTION_FACTORS},
    **{f: "sentiment_lexicon" for f in SENTIMENT_LEX_FACTORS},
    **{f: "sentiment_cls" for f in SENTIMENT_CLS_FACTORS},
    "LEGACY": "legacy_control",
    "LEGACY_lag1": "legacy_control",
    "PROTO_corr_ema31": "legacy_control",
    "PROTO_corr_ema5": "legacy_control",
}
FACTOR_ROLE = {f: ("core" if f in CORE_FACTORS else "legacy_control") for f in ALL_SCORECARD_FACTORS}
FACTOR_LABELS = {
    "NAR_8": "NAR_8（δ=0.8）",
    "NAR_binary": "NAR_binary（二值）",
    "NAR_5": "NAR_5（δ=0.5）",
    "NAR_daily": "NAR_daily（当日）",
    "LEX_daily": "LEX_daily（词典当日）",
    "LEX_5": "LEX_5（词典 δ=0.5）",
    "LEX_8": "LEX_8（词典 δ=0.8）",
    "CLS_daily": "CLS_daily（弱监督当日）",
    "CLS_5": "CLS_5（弱监督 δ=0.5）",
    "CLS_8": "CLS_8（弱监督 δ=0.8）",
    "LEGACY": "旧因子（原样，含时点泄漏）",
    "LEGACY_lag1": "旧因子（滞后 1 日）",
    "PROTO_corr_ema31": "旧原型（修正时点）",
    "PROTO_corr_ema5": "旧原型（δ=0.5，修正）",
}

# 制图字体
FIGURE_FONT = "Microsoft YaHei"
