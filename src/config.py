"""项目级路径与实验参数。

所有模块共用该配置，保证样本区间、评估窗口和随机种子一致：
- 新闻样本：2022-01-01 ~ 2026-08-08 23:59:59（与仓库已有的 BGE 句向量缓存对齐）；
- 信号区间：2022-01-04 ~ 2026-08-07（A 股交易日）；
- 前向收益使用完整价格缓存（截至 2026-12-15），因此信号区间尾部也有完整 1/5/10 日前向收益；
- 2022-01-04 ~ 2024-12-31 为开发期（dev），2025-01-01 ~ 2026-08-07 为留出期（holdout；代码/表格沿用该标签，但 δ=0.8 的选择参考过该窗口表现，实际按复核/稳健性窗口而非未触碰独立确认集解读）。
- 5 日分块多头与多头超额成本只按多头换手 turnover_long 扣除；多空价差按 turnover_total=to_long+to_short 扣除。
"""
from __future__ import annotations

from datetime import time as dtime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "rawdata"
PROCESSED_DIR = DATA_DIR / "processed_data"
CACHE_DIR = DATA_DIR / "cache"
LEGACY_FACTOR_DIR = DATA_DIR / "factor"
LEGACY_BACKTEST_DIR = DATA_DIR / "backtest"
FACTOR_V2_DIR = DATA_DIR / "factor_v2"
RESULTS_DIR = DATA_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

PRICE_CACHE = CACHE_DIR / "prices_all_a_qfq.csv"
NEWS_EMBED_CACHE = CACHE_DIR / "news_embeddings.npy"
PROTO_EMBED_CACHE = CACHE_DIR / "dict_proto_embeddings.npy"
LEGACY_FACTOR_DATA = LEGACY_BACKTEST_DIR / "factor_data.csv"

# 新闻样本边界（含首尾）
NEWS_SAMPLE_START = "2022-01-01 00:00:00"
NEWS_SAMPLE_END = "2026-08-08 23:59:59"
# 信号与评估的交易日边界
SIGNAL_START = "2022-01-04"
SIGNAL_END = "2026-08-07"
DEV_END = "2024-12-31"
HOLDOUT_START = "2025-01-01"

# 收盘/新闻时点划分：15:00 及以后的新闻计入下一交易日
MARKET_CLOSE = dtime(15, 0, 0)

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
COST_BPS_LIST = (0, 5, 10, 20)
BLOCK_DAYS = 5
PLACEBO_B = 1000
PLACEBO_SEED = 20261221

# 制图字体
FIGURE_FONT = "Microsoft YaHei"
