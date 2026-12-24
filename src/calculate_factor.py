"""兼容入口：`python src/calculate_factor.py` 现在调用新版因子构造流程。

旧版“25 组对称原型 + 自然日 EMA + 全 A 股（含量价为 0 的股票）”的代码已归档到
`archive/original_v1/src/calculate_factor.py`，其中旧原型模板与得分函数由
`src/legacy_prototype.py` 保留，仅用于诊断与对照。

新流程见 `src/factor_model.py`：
- 读取去重后的新闻样本与 BGE 句向量；
- 复算旧原型并输出诊断（不用于正式因子）；
- 词典弱标签 + 逐年 walk-forward 弱监督情绪得分；
- 修正新闻时点（统一 T+1：无论当天何时发布，均计入下一个交易日）后构造 NAR 关注度反转主因子及对照因子；
- 输出到 data/factor_v2/ 与 data/results/tables/。
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from factor_model import main

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
