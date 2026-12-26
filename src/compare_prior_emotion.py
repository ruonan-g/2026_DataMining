# -*- coding: utf-8 -*-
"""前文"嵌入 + 合成基准"情绪打分与本文口径的同口径对照（报告"与前文情绪构造的衔接"一节）。

对照对象（小组前序部分）：BGE-small-zh-v1.5（512 维）句向量 + 25 组人工原型 proto25 /
合成基准 macro_syn128 / ashare_syn128，四种打分 mean_diff / max_match / argmax_pair / LR(C=1)，
共 11 个配置（ashare_syn128 不跑 argmax_pair）。前文仓库缓存的基准向量（bge_*.npy）
已复制到本仓库 data/cache/prior_bge/（前半为正基准、后半为负基准，float32）。

本文口径：2023-01-01 ~ 2026-08-07 公平窗口（871 日）、活跃池、开盘到开盘收益、min_n=50、
EMA(δ=0.8, gain=0.2)（与 LEX_8 / CLS_8 相同）。另输出两列对照：
  win_ema31_*  —— 同一 871 日窗口改用前文默认 EMA(0.31, 0.9) 的 h=1 IC / NW t，用于隔离 EMA 差异；
  full_ema31_* —— 前文原口径复现（2022-01-04 ~ 2026-08-07 全样本、EMA(0.31, 0.9)、h=1），
                  应与前文仓库 data/comparison/scoring_methods/matching_vs_mean_comparison.csv
                  一致（如 macro_syn128|mean_diff 0.0058、t=2.93）。

输入：data/factor_v2/factor_panel.npz、data/cache/news_embeddings.npy、data/cache/prior_bge/bge_*.npy
输出：data/results/prior_emotion_comparison/prior_bge_same_caliber_2023_2026.csv
运行：python src/compare_prior_emotion.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation as ev  # noqa: E402
from data_utils import (build_matrix, ema, load_news_with_embeddings,  # noqa: E402
                        map_trade_date)

WIN = ("2023-01-01", "2026-08-07")
FULL = ("2022-01-04", "2026-08-07")
BENCHES = ["proto25", "macro_syn128", "ashare_syn128"]
SCORINGS = ["mean_diff", "max_match", "argmax_pair", "LR"]


def score_mean_diff(E, D):
    """均值距离差：E 与 (正均值 − 负均值) 方向轴的内积（整体缩放不影响排序类指标，故不归一化）。"""
    n = D.shape[0] // 2
    axis = (D[:n].mean(0) - D[n:].mean(0)).astype(np.float32)
    return (E @ axis).astype(np.float32)


def score_max_match(E, D):
    """最近邻极值差：max 余弦匹配正基准 − max 余弦匹配负基准（余弦先截断到 [−1, 1]）。"""
    n = D.shape[0] // 2
    ps = np.clip(E @ D[:n].T, -1, 1)
    ns = np.clip(E @ D[n:].T, -1, 1)
    return (ps.max(1) - ns.max(1)).astype(np.float32)


def score_argmax_pair(E, D):
    """配对方向轴投影：先找与新闻最匹配的基准对，再投影到该对（正−负）的归一化方向轴。"""
    n = D.shape[0] // 2
    pos, neg = D[:n], D[n:]
    ps = np.clip(E @ pos.T, -1, 1)
    ns = np.clip(E @ neg.T, -1, 1)
    best = np.argmax(np.maximum(ps, ns), axis=1)
    diff = pos - neg
    axis = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
    return (E @ axis.T)[np.arange(E.shape[0]), best].astype(np.float32)


def score_lr(E, D, C=1.0):
    """逻辑回归（sklearn，C=1）：在基准向量上拟合正/负二分类，输出决策函数。"""
    n = D.shape[0] // 2
    y = np.array([1] * n + [0] * n)
    clf = LogisticRegression(C=C, max_iter=1000).fit(D, y)
    return clf.decision_function(E).astype(np.float32)


SCORE_FNS = {"mean_diff": score_mean_diff, "max_match": score_max_match,
             "argmax_pair": score_argmax_pair, "LR": score_lr}


def configs():
    for bm in BENCHES:
        for sm in SCORINGS:
            if bm == "ashare_syn128" and sm == "argmax_pair":
                continue
            yield bm, sm


def xs_spearman(a, b, active, calendar, start, end, min_n=50):
    """日均横截面 Spearman 相关（活跃池内，至少 min_n 只）。"""
    idx = np.where((calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end)))[0]
    vals = []
    for t in idx:
        mm = active[:, t] & np.isfinite(a[:, t]) & np.isfinite(b[:, t])
        if mm.sum() < min_n:
            continue
        x, y = a[mm, t], b[mm, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        c = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
        if np.isfinite(c):
            vals.append(c)
    return float(np.mean(vals)) if vals else np.nan


def main():
    ap = argparse.ArgumentParser(description="前文 BGE 情绪打分的同口径重算（与前文原口径复现对照）")
    ap.add_argument("--bench-dir", type=Path, default=ROOT / "data" / "cache" / "prior_bge",
                    help="前文 BGE 基准向量缓存目录（bge_proto25.npy 等）")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "results" / "prior_emotion_comparison",
                    help="输出目录")
    args = ap.parse_args()
    bdir = args.bench_dir
    for bm in BENCHES:
        if not (bdir / f"bge_{bm}.npy").exists():
            raise SystemExit(f"找不到基准向量：{bdir / f'bge_{bm}.npy'}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = ev.load_panel()
    calendar, codes, active, fwd = data["calendar"], data["codes"], data["active"], data["fwd"]
    factors = data["factors"]

    news, emb, _ = load_news_with_embeddings()
    news["trade_date"] = pd.to_datetime(map_trade_date(news["dt"], data["prices"].index))
    in_price = news["related_code"].isin(set(codes))
    in_cal = news["trade_date"].notna() & news["trade_date"].isin(calendar)
    m = (in_price & in_cal).to_numpy()
    sub = news.loc[m].reset_index(drop=True)
    e_bge = np.ascontiguousarray(emb[m])
    print(f"[1] 建模新闻 {len(sub)} 条，用时 {time.time() - t0:.0f}s", flush=True)

    rows = []
    for bm, sm in configs():
        D = np.load(bdir / f"bge_{bm}.npy")
        sc = SCORE_FNS[sm](e_bge, D)
        raw = build_matrix(sub.assign(s=sc), codes, calendar, "s", "sum").astype(np.float64)
        fac8 = ema(raw, 0.8, 0.2)
        r = {"config": f"{bm}|{sm}", "bench": bm, "scoring": sm}
        for h in (1, 5, 10):
            s = ev.summarize(ev.eval_factor(fac8, fwd[h], active, calendar, WIN[0], WIN[1], min_n=50), h)
            r[f"IC_h{h}"], r[f"t_h{h}"] = s["IC"], s["t_NW"]
            if h == 1:
                r["Q5_minus_Q1_h1_pct"] = s["Q5_minus_Q1_pct"]
                r["n_days"] = s["n_days"]
        res, _ = ev.portfolio_daily(fac8, fwd[1], active, calendar, WIN[0], WIN[1])
        r["daily_net_excess_long"] = res["net_long_excess_fee"]["ann_ret"] * 100
        r["daily_gross_excess_long"] = res["excess_long_vs_active"]["ann_ret"] * 100
        r["daily_net_spread"] = res["net_spread_fee"]["ann_ret"] * 100
        r["daily_net_spread_sharpe"] = res["net_spread_fee"]["sharpe"]
        for fname in ("CLS_8", "LEX_8", "NAR_8"):
            r[f"corr_{fname}"] = xs_spearman(fac8, factors[fname], active, calendar, WIN[0], WIN[1])
        fac31 = ema(raw, 0.31, 0.9)
        s31w = ev.summarize(ev.eval_factor(fac31, fwd[1], active, calendar, WIN[0], WIN[1], min_n=50), 1)
        r["win_ema31_IC_h1"], r["win_ema31_t_h1"] = s31w["IC"], s31w["t_NW"]
        s31 = ev.summarize(ev.eval_factor(fac31, fwd[1], active, calendar, FULL[0], FULL[1], min_n=50), 1)
        r["full_ema31_IC_h1"], r["full_ema31_t_h1"] = s31["IC"], s31["t_NW"]
        rows.append(r)
        print(f"    {r['config']:24s} IC_h1={r['IC_h1']:+.4f} t={r['t_h1']:+.2f} "
              f"IC_h5={r['IC_h5']:+.4f} t={r['t_h5']:+.2f} "
              f"win31={r['win_ema31_IC_h1']:+.4f}({r['win_ema31_t_h1']:+.2f}) "
              f"full31={r['full_ema31_IC_h1']:+.4f}({r['full_ema31_t_h1']:+.2f}) "
              f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("IC_h1", ascending=False).reset_index(drop=True)
    df.to_csv(out / "prior_bge_same_caliber_2023_2026.csv", index=False, encoding="utf-8-sig")
    print(f"[2] 已保存：{out / 'prior_bge_same_caliber_2023_2026.csv'}（总用时 {time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
