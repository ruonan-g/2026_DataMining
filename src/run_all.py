"""一键运行全部分析流程并保存日志到 data/results/run_log.txt。

阶段：
  audit     数据审计（样本量、映射、时点分布、活跃池、年度/日度统计）
  factors   旧原型诊断 + 弱监督情绪得分 + 日频因子面板（data/factor_v2）
  eval      因子比较、时点审计、主因子评估、稳健性、FM 回归、组合回测、安慰剂
  event     新闻事件窗口异常收益
  figures   生成 data/results/figures 下的 10 张报告图

运行：
  python src/run_all.py                 # 全部阶段
  python src/run_all.py audit factors   # 只运行指定阶段
前置条件：data/processed_data、data/cache/news_embeddings.npy、
         data/cache/dict_proto_embeddings.npy、data/cache/prices_all_a_qfq.csv、
         data/cache/prices_all_a_qfq_open.csv 已存在。
说明：报告“与前文情绪构造的衔接”一节的前文对照表不属于本流水线，
      由 src/compare_prior_emotion.py 单独生成（读取 data/cache/prior_bge/）。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RESULTS_DIR


STAGES = ["audit", "factors", "eval", "event", "figures"]


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _run_stage(name: str):
    t0 = time.time()
    print(f"\n{'=' * 78}\n[{datetime.now().strftime('%H:%M:%S')}] 开始阶段：{name}\n{'=' * 78}")
    if name == "audit":
        from data_audit import run_audit
        run_audit()
    elif name == "factors":
        from factor_model import main as factor_main
        factor_main()
    elif name == "eval":
        from evaluation import main as eval_main
        eval_main()
    elif name == "event":
        from event_study import run_event_study
        run_event_study()
    elif name == "figures":
        from make_figures import main as fig_main
        fig_main()
    else:
        raise ValueError(f"未知阶段：{name}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 阶段 {name} 完成，耗时 {time.time() - t0:.1f}s")


def main(stages=None):
    stages = stages or STAGES
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"未知阶段：{unknown}，可选：{STAGES}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "run_log.txt"
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log_fh:
        tee = _Tee(sys.stdout, log_fh)
        with contextlib.redirect_stdout(tee):
            print(f"\n########## run_all 开始 {datetime.now().isoformat(timespec='seconds')} 阶段={stages} ##########")
            for st in stages:
                _run_stage(st)
            print(f"\n########## run_all 全部完成，总耗时 {time.time() - t0:.1f}s；日志：{log_path} ##########")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="一键运行新闻因子研究流程")
    parser.add_argument("stages", nargs="*", help=f"要运行的阶段，默认全部：{STAGES}")
    args = parser.parse_args()
    main(args.stages or None)
