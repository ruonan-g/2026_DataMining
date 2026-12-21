"""兼容入口：`python src/backtest.py` 现在调用新版评估流程。

旧版 Alphalens 回测（1D/7D/14D 与代码不一致、全股票池、未做时点/样本外区分、依赖
data/backtest/factor_data.csv 这个 LFS 大文件）已归档到
`archive/original_v1/src/backtest.py`。

新评估见 `src/evaluation.py`：直接读取 data/factor_v2/factor_panel.npz 与价格缓存，
输出 RankIC / Newey-West t / 五分组收益 / 逐年与留出期 / 衰减敏感性 / 稳健性 /
条件分组 / 合成控制（Fama-MacBeth 截面回归）/ 日频与 5 日分块组合及成本敏感性 /
置换安慰剂检验，全部表格保存到 data/results/tables/。
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation import main

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
