"""事件研究：映射日前后 0~10 个交易日的原始收益与异常收益。

口径：
- 事件日 d 为新闻按统一 T+1 规则映射到的交易日（该日开盘前新闻已知）；
- 收益采用开盘到开盘口径：第 k 日收益 = open_{d+k+1} / open_{d+k} - 1，
  即 k=0 为 d 日开盘买入、d+1 日开盘卖出/换仓的首个可交易持有期收益；
- 异常收益 = 个股日收益 - 当日全价格池等权平均收益（同为开盘到开盘）；
- 分组：全部事件；词典弱标签（正/负/中性）；弱监督分类器样本外得分（>0.5 / <-0.5 / 其余，2023 年起）；
- 同时报告事件层面 t 值与按事件日聚合的日度组合 NW t 值（后者控制同日消息的横截面相关）。

输出：data/results/tables/event_study.csv

运行：python src/event_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FACTOR_V2_DIR, SIGNAL_END, SIGNAL_START, TABLES_DIR
from data_utils import load_open_prices
from evaluation import nw_tstat


K_MAX = 10


def run_event_study() -> pd.DataFrame:
    prices = load_open_prices()
    dates = prices.index
    codes = prices.columns.tolist()
    date_pos = pd.Series(np.arange(len(dates)), index=dates)

    # 每个交易日的开盘到开盘收益：open_{t+1}/open_t - 1
    daily_ret = prices.shift(-1) / prices - 1.0
    mkt = daily_ret.mean(axis=1).to_numpy(dtype=np.float64)  # 全价格池等权市场收益
    ret_np = daily_ret.to_numpy(dtype=np.float64)  # [dates x codes]

    news = pd.read_pickle(FACTOR_V2_DIR / "news_scores.pkl")
    news["trade_date"] = pd.to_datetime(news["trade_date"])
    price_set = set(codes)
    ev = news[
        news["related_code"].isin(price_set)
        & news["trade_date"].notna()
        & (news["trade_date"] >= pd.Timestamp(SIGNAL_START))
        & (news["trade_date"] <= pd.Timestamp(SIGNAL_END))
    ].copy().reset_index(drop=True)
    ev["d_pos"] = ev["trade_date"].map(date_pos).astype(int)
    ev["c_pos"] = pd.Categorical(ev["related_code"], categories=codes).codes
    print(f"事件样本：{len(ev)} 条（价格池、信号区间内），唯一交易日 {ev['d_pos'].nunique()} 个")

    # 分组标记
    ev["group_all"] = True
    ev["weak_pos"] = ev["weak_label"] == 1
    ev["weak_neg"] = ev["weak_label"] == -1
    ev["weak_neu"] = ev["weak_label"] == 0
    has_cls = ev["cls_score"].notna()
    ev["cls_pos"] = has_cls & (ev["cls_score"] > 0.5)
    ev["cls_neg"] = has_cls & (ev["cls_score"] < -0.5)
    ev["cls_neu"] = has_cls & (ev["cls_score"].abs() <= 0.5)
    groups = [
        ("all", "全部新闻", np.ones(len(ev), dtype=bool)),
        ("lex_pos", "词典弱标签正面（净分≥2且无反向命中）", ev["weak_pos"].to_numpy()),
        ("lex_neg", "词典弱标签负面（净分≤-2且无正向命中）", ev["weak_neg"].to_numpy()),
        ("lex_neutral", "词典中性（弱标签弃权）", ev["weak_neu"].to_numpy()),
        ("cls_pos", "分类器正面（分数>0.5，2023+）", ev["cls_pos"].to_numpy()),
        ("cls_neg", "分类器负面（分数<-0.5，2023+）", ev["cls_neg"].to_numpy()),
        ("cls_neutral", "分类器中性（|分数|≤0.5，2023+）", ev["cls_neu"].to_numpy()),
    ]

    rows = []
    for gkey, gname, mask in groups:
        idx = np.where(mask)[0]
        d0 = ev["d_pos"].to_numpy()[idx]
        c0 = ev["c_pos"].to_numpy()[idx]
        cum = 0.0
        for k in range(K_MAX + 1):
            tp = d0 + k
            ok = tp < len(dates)
            if not np.any(ok):
                continue
            tp_ok = tp[ok]
            c_ok = c0[ok]
            raw = ret_np[tp_ok, c_ok]
            abn = raw - mkt[tp_ok]
            fin = np.isfinite(abn)
            if fin.sum() == 0:
                continue
            raw_m = float(np.nanmean(raw[fin]))
            abn_m = float(np.nanmean(abn[fin]))
            cum += abn_m
            n_ev = int(fin.sum())
            t_event = float(abn_m / (np.nanstd(abn[fin], ddof=1) / np.sqrt(n_ev))) if n_ev > 1 else np.nan
            # 按事件日聚合的等权组合异常收益
            day_ser = pd.Series(abn[fin]).groupby(tp_ok[fin]).mean()
            day_mean = float(day_ser.mean()) if len(day_ser) else np.nan
            t_day = nw_tstat(day_ser.to_numpy(), max(k + 1, 1)) if len(day_ser) >= 5 else np.nan
            rows.append({
                "group": gkey,
                "group_label": gname,
                "k": k,
                "n_events": n_ev,
                "n_days": int(len(day_ser)),
                "raw_mean_pct": raw_m * 100,
                "abn_mean_pct": abn_m * 100,
                "day_mean_pct": day_mean * 100,
                "cum_abn_pct": cum * 100,
                "t_event": t_event,
                "t_day_nw": t_day,
            })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "event_study.csv", index=False, encoding="utf-8-sig")

    print("\n事件研究摘要（abn_mean_pct / t_day_nw）")
    for gkey, _, _ in groups:
        sub = out[(out.group == gkey) & (out.k.isin([0, 1, 2, 5, 10]))]
        if sub.empty:
            continue
        txt = " | ".join(f"k{int(r.k)} {r.abn_mean_pct:+.3f}% (day-t {r.t_day_nw:+.1f}, n={int(r.n_events)})" for r in sub.itertuples())
        print(f"{gkey:>12s}: {txt}")
    print(f"\n事件研究表已保存：{TABLES_DIR / 'event_study.csv'}")
    return out


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_event_study()
