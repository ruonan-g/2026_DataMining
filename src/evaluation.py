"""因子评估：IC、分组、稳健性、Fama-MacBeth、组合回测与安慰剂检验。

所有因子均按“高值 = 预期高收益”统一方向：NAR 高表示近期新闻关注度低（关注度反转）。
评价口径：
- 主样本：活跃股票池 = 过去 5 个交易日内至少有一条映射到该股票的价格池新闻；
- 收益口径：开盘到开盘，fwd_h[t] = open[t+h]/open[t] - 1；信号日 t 开盘买入，t+h 日开盘卖出/换仓；
- 因子比较的公开窗口：2023-01-01 ~ 2026-08-07（弱监督情绪因子 2023 年起有样本外值）；
- NAR 主检验同时报告全样本、开发期 2022-2024、留出期 2025-2026 与分年度结果；2025-2026 曾参与 δ=0.8 选择，仅作复核/稳健性窗口；
- IC 为日度 RankIC（Spearman）；NW t 为 Newey-West HAC t 值，滞后阶数 = max(h, 1)；
- 因子比较的公平窗口为 2023-01-01 ~ 2026-08-07（CLS 弱监督情绪得分 2023 年起逐年滚动生成）；
- 组合成本统一按买入、卖出换手分别乘以对应费率：买入 11bps；卖出 2023-08-28 前 21bps、当日起 16bps
  （佣金双边 3bps + 滑点双边 8bps + 印花税卖出单边 10/5bps；不含融券费）；
- 多空价差同时扣除多头与空头两腿成本；多头与多头超额只扣除多头腿成本；
- 每个因子均计算 IC/ICIR、组合 Sharpe 与年化超额收益率（毛/净），并输出到 factor_scorecard_2023_2026.csv；
- 安慰剂为固定 NAR_8/δ=0.8/h=1 的单假设置换检验，未做多重检验校正。

运行：python src/evaluation.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    ALL_SCORECARD_FACTORS,
    ATTENTION_FACTORS,
    BLOCK_DAYS,
    BUY_COST_BPS,
    COMMISSION_BPS,
    CORE_FACTORS,
    DEV_END,
    FACTOR_GROUP,
    FACTOR_LABELS,
    FACTOR_ROLE,
    FACTOR_V2_DIR,
    FM_MIN_STOCKS,
    HOLDOUT_START,
    HORIZONS,
    MIN_STOCKS,
    NAR_DECAY,
    NAR_GAIN,
    PLACEBO_B,
    PLACEBO_SEED,
    SELL_COST_BPS_AFTER,
    SELL_COST_BPS_BEFORE,
    SENTIMENT_LEX_FACTORS,
    SIGNAL_END,
    SIGNAL_START,
    SLIPPAGE_BPS,
    STAMP_DUTY_BPS_AFTER,
    STAMP_DUTY_BPS_BEFORE,
    STAMP_DUTY_SWITCH_DATE,
    TABLES_DIR,
)
from data_utils import ema, forward_returns, load_open_prices, load_prices


# ---------------------------------------------------------------------------
# 基础统计工具
# ---------------------------------------------------------------------------
def nw_tstat(x, lag: int) -> float:
    """Newey-West HAC t 统计量（Bartlett 核）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return np.nan
    mu = x.mean()
    xc = x - mu
    gamma0 = np.dot(xc, xc) / n
    var = gamma0
    for l in range(1, lag + 1):
        gl = np.dot(xc[l:], xc[:-l]) / n
        var += 2.0 * (1.0 - l / (lag + 1.0)) * gl
    se = np.sqrt(max(var, 1e-18) / n)
    return float(mu / se)


def rank01(x: np.ndarray) -> np.ndarray:
    n = len(x)
    return (rankdata(x, method="average") - 0.5) / n


def _dates_mask(calendar: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return (calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))


def _factor_matrix(factors: dict[str, np.ndarray], name: str) -> np.ndarray:
    """返回因子矩阵；LEGACY_lag1 为旧因子整体右移一个交易日。"""
    if name == "LEGACY_lag1":
        base = factors["LEGACY"]
        lag = np.full_like(base, np.nan)
        lag[:, 1:] = base[:, :-1]
        return lag
    return factors[name]


# ---------------------------------------------------------------------------
# 因子 IC 与分组
# ---------------------------------------------------------------------------
def eval_factor(
    fac: np.ndarray,
    fwd_h: np.ndarray,
    active: np.ndarray,
    calendar: pd.DatetimeIndex,
    start: str,
    end: str,
    min_n: int = MIN_STOCKS,
    exclude_dates: np.ndarray | None = None,
) -> dict:
    """计算逐日 RankIC、五分组收益与 Q5-Q1（均为原始收益，非年化）。"""
    idx_date = np.where(_dates_mask(calendar, start, end))[0]
    ics, dates, qmeans, spreads, cov = [], [], [], [], []
    for t in idx_date:
        if exclude_dates is not None and not isinstance(exclude_dates, (bool, np.bool_)) and bool(exclude_dates[t]):
            continue
        a = active[:, t] & np.isfinite(fac[:, t]) & np.isfinite(fwd_h[:, t])
        n = int(a.sum())
        if n < min_n:
            continue
        x = fac[a, t]
        y = fwd_h[a, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        rx = rankdata(x, method="average")
        ry = rankdata(y, method="average")
        if np.std(rx) == 0 or np.std(ry) == 0:
            continue
        ic = float(np.corrcoef(rx, ry)[0, 1])
        if not np.isfinite(ic):
            continue
        ics.append(ic)
        dates.append(calendar[t])
        cov.append(n)
        r_ord = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((r_ord - 1) * 5 / n).astype(int), 4)
        qm = np.array([y[q == k].mean() if np.any(q == k) else np.nan for k in range(5)])
        qmeans.append(qm)
        spreads.append(qm[4] - qm[0])
    ics = np.asarray(ics, dtype=float)
    return {
        "ic": ics,
        "dates": np.asarray(dates, dtype="datetime64[ns]"),
        "qmeans": np.asarray(qmeans, dtype=float) if qmeans else np.empty((0, 5)),
        "spreads": np.asarray(spreads, dtype=float),
        "active_n": np.asarray(cov, dtype=float),
    }


def summarize(res: dict, h: int) -> dict:
    ic = res["ic"]
    n = len(ic)
    if n == 0:
        return {
            "n_days": 0, "avg_active": np.nan, "IC": np.nan, "IC_std": np.nan, "ICIR": np.nan,
            "t_naive": np.nan, "t_NW": np.nan, "pos_ratio": np.nan,
            **{f"Q{k+1}_pct": np.nan for k in range(5)}, "Q5_minus_Q1_pct": np.nan,
        }
    mu = ic.mean()
    sd = ic.std(ddof=0)
    out = {
        "n_days": n,
        "avg_active": float(res["active_n"].mean()),
        "IC": float(mu),
        "IC_std": float(sd),
        "ICIR": float(mu / sd) if sd > 0 else np.nan,
        "t_naive": float(mu / sd * np.sqrt(n)) if sd > 0 else np.nan,
        "t_NW": nw_tstat(ic, max(h, 1)),
        "pos_ratio": float((ic > 0).mean()),
    }
    qm = res["qmeans"].mean(axis=0) * 100 if len(res["qmeans"]) else np.full(5, np.nan)
    for k in range(5):
        out[f"Q{k+1}_pct"] = float(qm[k])
    out["Q5_minus_Q1_pct"] = float(np.mean(res["spreads"]) * 100)
    return out


# ---------------------------------------------------------------------------
# 因子面板与价格数据加载
# ---------------------------------------------------------------------------
def load_panel():
    z = np.load(FACTOR_V2_DIR / "factor_panel.npz", allow_pickle=False)
    codes = [str(c) for c in z["codes"]]
    calendar = pd.DatetimeIndex(pd.to_datetime(z["calendar"]))
    factors = {
        k: z[k].astype(np.float64)
        for k in z.files
        if k not in ("codes", "calendar", "cnt", "active")
    }
    cnt = z["cnt"].astype(np.float64)
    active = z["active"].astype(bool)

    prices = load_prices().reindex(columns=codes)
    prices = prices.reindex(prices.index.union(calendar)).sort_index()
    assert (prices.columns.tolist() == codes)
    open_prices = load_open_prices().reindex(columns=codes)
    open_prices = open_prices.reindex(open_prices.index.union(calendar)).sort_index()
    assert (open_prices.columns.tolist() == codes)
    fwd = forward_returns(open_prices, calendar, HORIZONS)
    return {
        "codes": codes,
        "calendar": calendar,
        "factors": factors,
        "cnt": cnt,
        "active": active,
        "prices": prices,
        "open_prices": open_prices,
        "fwd": fwd,
    }


def build_controls(prices: pd.DataFrame, calendar: pd.DatetimeIndex, codes: list[str]) -> dict[str, np.ndarray]:
    """价格控制变量：全部基于 t-1 日收盘，确保在 t 日开盘交易前可得。"""
    prev_close = prices.shift(1)
    ret1 = prev_close.pct_change(fill_method=None)
    ret5 = prev_close / prev_close.shift(5) - 1.0
    ret20 = prev_close / prev_close.shift(20) - 1.0
    vol20 = ret1.rolling(20, min_periods=15).std()
    logp = np.log(prev_close)
    controls = {
        "ret1": ret1,
        "ret5": ret5,
        "ret20": ret20,
        "vol20": vol20,
        "logp": logp,
    }
    return {
        k: v.reindex(index=calendar, columns=codes).to_numpy(dtype=np.float64).T
        for k, v in controls.items()
    }


# ---------------------------------------------------------------------------
# 1) 旧原型 / 时点审计与因子比较
# ---------------------------------------------------------------------------
def run_factor_comparisons(data: dict):
    calendar, active, fwd, factors = data["calendar"], data["active"], data["fwd"], data["factors"]
    rows = []

    active_all = np.ones_like(active, dtype=bool)

    def add(label, fac, h, window, universe, start, end):
        act = active_all if universe == "all_price" else active
        res = eval_factor(fac, fwd[h], act, calendar, start, end, min_n=MIN_STOCKS)
        s = summarize(res, h)
        rows.append({"factor": label, "window": window, "universe": universe, "h": h, **s})

    # 旧版因子：按原样（含未来信息泄漏）与滞后 1 个交易日（近似修正时点）
    legacy = factors["LEGACY"]
    legacy_lag = np.full_like(legacy, np.nan)
    legacy_lag[:, 1:] = legacy[:, :-1]

    for h in HORIZONS:
        add("LEGACY_as_is", legacy, h, "2022-2026", "active", SIGNAL_START, SIGNAL_END)
        add("LEGACY_lag1", legacy_lag, h, "2022-2026", "active", SIGNAL_START, SIGNAL_END)
        add("LEGACY_as_is", legacy, h, "2022-2026", "all_price", SIGNAL_START, SIGNAL_END)
        add("LEGACY_lag1", legacy_lag, h, "2022-2026", "all_price", SIGNAL_START, SIGNAL_END)
        add("PROTO_corr_ema31", factors["PROTO_corr_ema31"], h, "2022-2026", "active", SIGNAL_START, SIGNAL_END)
        add("NAR_8", factors["NAR_8"], h, "2022-2026", "active", SIGNAL_START, SIGNAL_END)
    timing_df = pd.DataFrame(rows)
    timing_df.to_csv(TABLES_DIR / "legacy_timing_audit.csv", index=False, encoding="utf-8-sig")

    # 公平窗口（2023-2026，活跃池）比较不同因子
    comp_rows = []
    comp_factors = [
        "LEGACY",
        "LEGACY_lag1",
        "PROTO_corr_ema31",
        "PROTO_corr_ema5",
        "LEX_daily",
        "LEX_5",
        "LEX_8",
        "CLS_daily",
        "CLS_5",
        "CLS_8",
        "NAR_daily",
        "NAR_5",
        "NAR_binary",
        "NAR_8",
    ]
    for name in comp_factors:
        fac = legacy_lag if name == "LEGACY_lag1" else factors[name]
        for h in HORIZONS:
            res = eval_factor(fac, fwd[h], active, calendar, "2023-01-01", SIGNAL_END, min_n=MIN_STOCKS)
            s = summarize(res, h)
            comp_rows.append({"factor": name, "window": "2023-2026", "universe": "active", "h": h, **s})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TABLES_DIR / "factor_comparison_2023_2026.csv", index=False, encoding="utf-8-sig")

    # 旧版原始 Alphalens 产物口径（如存在真实 Git LFS 文件）可由报告直接引用；这里不再重算。
    print("\n[因子比较 2023-2026 活跃池] h=1 IC 一览：")
    show = comp_df[comp_df.h == 1][["factor", "IC", "t_NW", "Q5_minus_Q1_pct"]].sort_values("IC", ascending=False)
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return timing_df, comp_df


# ---------------------------------------------------------------------------
# 2) NAR 主检验：分期、分年、衰减敏感性、稳健性
# ---------------------------------------------------------------------------
def run_nar_main(data: dict) -> dict:
    calendar, active, fwd, factors, cnt = data["calendar"], data["active"], data["fwd"], data["factors"], data["cnt"]
    nar = factors["NAR_8"]
    windows = [
        ("full", SIGNAL_START, SIGNAL_END),
        ("dev_2022_2024", SIGNAL_START, DEV_END),
        ("holdout_2025_2026", HOLDOUT_START, SIGNAL_END),
        ("2022", "2022-01-04", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", SIGNAL_END),
    ]
    rows = []
    quintile_rows = []
    for wname, st, en in windows:
        for h in HORIZONS:
            res = eval_factor(nar, fwd[h], active, calendar, st, en, min_n=MIN_STOCKS)
            rows.append({"window": wname, "start": st, "end": en, "h": h, **summarize(res, h)})
            if wname == "full":
                qrow = {"h": h}
                for k in range(5):
                    qrow[f"Q{k+1}_pct"] = float(res["qmeans"][:, k].mean() * 100)
                qrow["Q5_minus_Q1_pct"] = float(res["spreads"].mean() * 100)
                qrow["n_days"] = len(res["ic"])
                quintile_rows.append(qrow)
    nar_df = pd.DataFrame(rows)
    nar_df.to_csv(TABLES_DIR / "nar_main_periods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quintile_rows).to_csv(TABLES_DIR / "nar_quintiles.csv", index=False, encoding="utf-8-sig")

    # 衰减系数敏感性（gain = 1 - decay）
    logc = np.log1p(cnt)
    decay_rows = []
    for d in [0.3, 0.5, 0.7, 0.8, 0.9]:
        mat = -ema(logc, d, 1.0 - d)
        for wname, st, en in [("full", SIGNAL_START, SIGNAL_END), ("dev_2022_2024", SIGNAL_START, DEV_END), ("holdout_2025_2026", HOLDOUT_START, SIGNAL_END)]:
            for h in HORIZONS:
                res = eval_factor(mat, fwd[h], active, calendar, st, en, min_n=MIN_STOCKS)
                s = summarize(res, h)
                decay_rows.append({"decay": d, "window": wname, "h": h, "n_days": s["n_days"], "IC": s["IC"], "t_NW": s["t_NW"], "Q5_minus_Q1_pct": s["Q5_minus_Q1_pct"]})
    decay_df = pd.DataFrame(decay_rows)
    decay_df.to_csv(TABLES_DIR / "decay_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 稳健性
    nar_lag = np.full_like(nar, np.nan)
    nar_lag[:, 1:] = nar[:, :-1]
    tot_news = cnt.sum(axis=0)
    thr = np.quantile(tot_news, 0.95)
    exclude_high = tot_news > thr
    exclude_months = np.isin(calendar.month.to_numpy(), [4, 8, 10])
    active_all = np.ones_like(active, dtype=bool)
    robustness_specs = [
        ("baseline_active", nar, active, None, SIGNAL_START, SIGNAL_END),
        ("lag_1_trading_day", nar_lag, active, None, "2022-01-05", SIGNAL_END),
        ("NAR_binary", factors["NAR_binary"], active, None, SIGNAL_START, SIGNAL_END),
        ("decay_0.5", factors["NAR_5"], active, None, SIGNAL_START, SIGNAL_END),
        ("NAR_daily", factors["NAR_daily"], active, None, SIGNAL_START, SIGNAL_END),
        ("all_price_universe", nar, active_all, None, SIGNAL_START, SIGNAL_END),
        ("exclude_top5pct_news_days", nar, active, exclude_high, SIGNAL_START, SIGNAL_END),
        ("exclude_Apr_Aug_Oct", nar, active, exclude_months, SIGNAL_START, SIGNAL_END),
        ("2023_2026_only", nar, active, None, "2023-01-01", SIGNAL_END),
    ]
    rob_rows = []
    for wname, st, en in [("full", SIGNAL_START, SIGNAL_END), ("holdout_2025_2026", HOLDOUT_START, SIGNAL_END)]:
        for name, mat, act, excl, tst, ten in robustness_specs:
            if wname == "holdout_2025_2026" and name == "2023_2026_only":
                continue
            # full 使用各检验自己的起始日；holdout 时统一截取到留出期
            start_eff = tst if wname == "full" else HOLDOUT_START
            end_eff = en
            for h in HORIZONS:
                res = eval_factor(mat, fwd[h], act, calendar, start_eff, end_eff, min_n=MIN_STOCKS, exclude_dates=excl)
                s = summarize(res, h)
                rob_rows.append({"window": wname, "test": name, "h": h, **s})
    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(TABLES_DIR / "robustness_tests.csv", index=False, encoding="utf-8-sig")

    # 条件分组：过去 20 日收益正/负
    ret20 = data["controls"]["ret20"]
    cond_rows = []
    dts = np.where(_dates_mask(calendar, "2023-01-01", SIGNAL_END))[0]
    for bucket in ["ret20<0", "ret20>=0"]:
        ics, qs = [], {k: [] for k in range(5)}
        for t in dts:
            a = active[:, t] & np.isfinite(ret20[:, t]) & np.isfinite(nar[:, t]) & np.isfinite(fwd[10][:, t])
            if a.sum() < 80:
                continue
            cond = ret20[:, t] < 0 if bucket == "ret20<0" else ret20[:, t] >= 0
            idx = np.where(a & cond)[0]
            if len(idx) < 60:
                continue
            x = nar[idx, t]
            y = fwd[10][idx, t]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            ic = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
            if not np.isfinite(ic):
                continue
            ics.append(ic)
            q = np.minimum(np.floor((rankdata(x, method="ordinal") - 1) * 5 / len(x)).astype(int), 4)
            for k in range(5):
                qs[k].append(y[q == k].mean())
        ics_arr = np.asarray(ics)
        cond_rows.append({
            "bucket": bucket, "h": 10, "n_days": len(ics_arr),
            "IC": float(ics_arr.mean()) if len(ics_arr) else np.nan,
            "t_NW": nw_tstat(ics_arr, 10),
            **{f"Q{k+1}_pct": float(np.mean(qs[k]) * 100) for k in range(5)},
            "Q5_minus_Q1_pct": float((np.mean(qs[4]) - np.mean(qs[0])) * 100),
        })
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(TABLES_DIR / "conditional_quintiles.csv", index=False, encoding="utf-8-sig")

    print("\n[NAR_8 主检验]")
    show = nar_df[(nar_df.window.isin(["full", "dev_2022_2024", "holdout_2025_2026"]))]
    print(show[["window", "h", "n_days", "IC", "t_NW", "Q5_minus_Q1_pct"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\n[稳健性 full h=1]")
    print(rob_df[(rob_df.window == "full") & (rob_df.h == 1)][["test", "n_days", "IC", "t_NW", "Q5_minus_Q1_pct"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return {"nar_df": nar_df, "decay_df": decay_df, "rob_df": rob_df, "cond_df": cond_df}


# ---------------------------------------------------------------------------
# 3) 相关性与 Fama-MacBeth 横截面回归
# ---------------------------------------------------------------------------
def run_correlations_and_fm(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    calendar, active, fwd, factors = data["calendar"], data["active"], data["fwd"], data["factors"]
    controls = data["controls"]
    dts = np.where(_dates_mask(calendar, "2023-01-01", SIGNAL_END))[0]

    # 与价格类控制变量的横截面 Spearman 相关
    corr_rows = []
    for fname in ["NAR_8", "CLS_5", "LEX_8"]:
        mat = factors[fname]
        for cname, cmat in controls.items():
            vals = []
            for t in dts:
                a = active[:, t] & np.isfinite(mat[:, t]) & np.isfinite(cmat[:, t])
                if a.sum() < 80:
                    continue
                x = mat[a, t]
                y = cmat[a, t]
                if np.std(x) == 0 or np.std(y) == 0:
                    continue
                v = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
                if np.isfinite(v):
                    vals.append(v)
            corr_rows.append({"factor": fname, "control": cname, "mean_spearman": float(np.mean(vals)) if vals else np.nan, "n_days": len(vals)})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(TABLES_DIR / "factor_control_corr.csv", index=False, encoding="utf-8-sig")

    # Fama-MacBeth：横截面 rank 回归，被解释变量为 h 日前向收益的横截面百分位
    controls_list = ["ret1", "ret5", "ret20", "vol20", "logp"]
    all_vars = {"NAR_8": factors["NAR_8"], "CLS_5": factors["CLS_5"], "LEX_8": factors["LEX_8"], **controls}
    specs = {
        "S1_price_controls": controls_list,
        "S2_NAR+controls": ["NAR_8"] + controls_list,
        "S3_tone_only": ["CLS_5", "LEX_8"],
        "S4_NAR+tone": ["NAR_8", "CLS_5", "LEX_8"],
        "S5_NAR+tone+controls": ["NAR_8", "CLS_5", "LEX_8"] + controls_list,
        "S6_NAR+CLS+controls": ["NAR_8", "CLS_5"] + controls_list,
        "S7_NAR+LEX+controls": ["NAR_8", "LEX_8"] + controls_list,
    }
    fm_rows = []
    for h in HORIZONS:
        ymat = fwd[h]
        coefs = {spec: {v: [] for v in vars_} for spec, vars_ in specs.items()}
        for t in dts:
            base = active[:, t] & np.isfinite(ymat[:, t])
            for v in all_vars.values():
                base &= np.isfinite(v[:, t])
            n = int(base.sum())
            if n < FM_MIN_STOCKS:
                continue
            yr = rank01(ymat[base, t])
            Xr = {k: rank01(mat[base, t]) for k, mat in all_vars.items()}
            for spec, vars_ in specs.items():
                X = np.column_stack([np.ones(n)] + [Xr[v] for v in vars_])
                b = np.linalg.lstsq(X, yr, rcond=None)[0]
                for i, v in enumerate(vars_):
                    coefs[spec][v].append(b[i + 1])
        for spec, vars_ in specs.items():
            for v in vars_:
                arr = np.asarray(coefs[spec][v], dtype=float)
                arr = arr[np.isfinite(arr)]
                fm_rows.append({
                    "spec": spec, "h": h, "variable": v,
                    "coef": float(arr.mean()) if len(arr) else np.nan,
                    "t_NW": nw_tstat(arr, max(h, 1)) if len(arr) else np.nan,
                    "n_days": len(arr),
                })
    fm_df = pd.DataFrame(fm_rows)
    fm_df.to_csv(TABLES_DIR / "fama_macbeth.csv", index=False, encoding="utf-8-sig")

    print("\n[Fama-MacBeth 2023-2026，关键系数]")
    shown = fm_df[fm_df.variable.isin(["NAR_8", "CLS_5", "LEX_8"]) & (fm_df.spec.isin(["S2_NAR+controls", "S4_NAR+tone", "S5_NAR+tone+controls"]))]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return corr_df, fm_df


def run_factor_cross_corr(data: dict) -> pd.DataFrame:
    """核心因子两两之间的日度横截面 Spearman 相关（2023-2026）。"""
    calendar, active, factors = data["calendar"], data["active"], data["factors"]
    dts = np.where(_dates_mask(calendar, "2023-01-01", SIGNAL_END))[0]
    rows = []
    for i, fa in enumerate(CORE_FACTORS):
        for fb in CORE_FACTORS[i + 1:]:
            ma, mb = factors[fa], factors[fb]
            vals = []
            for t in dts:
                m = active[:, t] & np.isfinite(ma[:, t]) & np.isfinite(mb[:, t])
                if m.sum() < 80:
                    continue
                x, y = ma[m, t], mb[m, t]
                if np.std(x) == 0 or np.std(y) == 0:
                    continue
                v = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
                if np.isfinite(v):
                    vals.append(v)
            rows.append({
                "factor_a": fa, "factor_b": fb,
                "mean_spearman": float(np.mean(vals)) if vals else np.nan,
                "n_days": len(vals),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "factor_cross_corr.csv", index=False, encoding="utf-8-sig")
    key_pairs = {
        ("NAR_8", "NAR_binary"), ("NAR_8", "LEX_8"), ("NAR_8", "CLS_8"),
        ("NAR_5", "LEX_5"), ("NAR_5", "CLS_5"), ("LEX_8", "CLS_8"),
    }
    print("\n[核心因子横截面相关 2023-2026，代表对]")
    key = df[df.apply(lambda r: (r["factor_a"], r["factor_b"]) in key_pairs, axis=1)]
    print(key.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return df


# ---------------------------------------------------------------------------
# 4) 组合回测（日频平衡 + 5 日分块平衡；统一买卖分边费率）
# ---------------------------------------------------------------------------
def _perf(r: np.ndarray, ann_factor: float, ddof: int = 1) -> dict:
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "mdd": np.nan}
    mu = r.mean() * ann_factor
    vol = r.std(ddof=ddof) * np.sqrt(ann_factor)
    cum = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
    mdd = float(np.min(cum / peaks - 1.0))
    return {"ann_ret": float(mu), "ann_vol": float(vol), "sharpe": float(mu / vol) if vol > 0 else np.nan, "mdd": mdd}


def _fee_rates(rebalance_date) -> tuple[float, float]:
    """调仓日适用的（买入费率, 卖出费率）：佣金+滑点+卖出单边印花税。"""
    buy = BUY_COST_BPS / 10000.0
    sell_bps = (
        SELL_COST_BPS_BEFORE
        if pd.Timestamp(rebalance_date) < pd.Timestamp(STAMP_DUTY_SWITCH_DATE)
        else SELL_COST_BPS_AFTER
    )
    return buy, sell_bps / 10000.0


def _turnover_sides(prev: set, cur: set) -> tuple[float, float]:
    """等权组合从 prev 调至 cur 的买入、卖出换手（占组合净值比例）。

    prev 为空表示从现金建仓：买入 1、卖出 0。满仓组合正常调仓时买、卖相等。
    """
    if not prev and not cur:
        return 0.0, 0.0
    if not prev:
        return 1.0, 0.0
    if not cur:
        return 0.0, 1.0
    n_prev, n_cur = len(prev), len(cur)
    common = len(prev & cur)
    w_prev, w_cur = 1.0 / n_prev, 1.0 / n_cur
    buy = (n_cur - common) * w_cur + common * max(w_cur - w_prev, 0.0)
    sell = (n_prev - common) * w_prev + common * max(w_prev - w_cur, 0.0)
    return float(buy), float(sell)


def portfolio_daily(signal, daily_ret, active, calendar, start, end):
    idxs = np.where(_dates_mask(calendar, start, end))[0]
    recs = []
    prev_top, prev_bot = set(), set()
    for t in idxs:
        a = active[:, t] & np.isfinite(signal[:, t]) & np.isfinite(daily_ret[:, t])
        if a.sum() < MIN_STOCKS:
            continue
        idx = np.where(a)[0]
        x = signal[idx, t]
        if np.std(x) == 0:
            continue
        n = len(idx)
        r_ord = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((r_ord - 1) * 5 / n).astype(int), 4)
        y = daily_ret[idx, t]
        qm = [y[q == k].mean() for k in range(5)]
        top, bot, bench = qm[4], qm[0], float(y.mean())
        cur_top = set(idx[q == 4].tolist())
        cur_bot = set(idx[q == 0].tolist())
        long_buy, long_sell = _turnover_sides(prev_top, cur_top)
        # 空头组合：开空/加空 = 卖出，平空/减空 = 买入
        short_sell, short_buy = _turnover_sides(prev_bot, cur_bot)
        buy_rate, sell_rate = _fee_rates(calendar[t])
        cost_long = long_buy * buy_rate + long_sell * sell_rate
        cost_short = short_buy * buy_rate + short_sell * sell_rate
        cost_spread = cost_long + cost_short
        recs.append({
            "date": calendar[t], "top": top, "bot": bot, "spread": top - bot, "bench": bench,
            "long_excess": top - bench,
            "long_buy": long_buy, "long_sell": long_sell,
            "short_buy": short_buy, "short_sell": short_sell,
            "to_long": max(long_buy, long_sell), "to_short": max(short_buy, short_sell),
            "cost_long": cost_long, "cost_short": cost_short, "cost_spread": cost_spread,
            "spread_net": (top - bot) - cost_spread,
            "long_net": top - cost_long,
            "long_excess_net": (top - bench) - cost_long,
            "short_leg_net": -bot - cost_short,
            "Q1_pct": qm[0] * 100, "Q2_pct": qm[1] * 100, "Q3_pct": qm[2] * 100,
            "Q4_pct": qm[3] * 100, "Q5_pct": qm[4] * 100,
        })
        prev_top, prev_bot = cur_top, cur_bot
    df = pd.DataFrame(recs)
    res = {}
    if df.empty:
        return res, df
    spread = df["spread"].to_numpy()
    top = df["top"].to_numpy()
    bot = df["bot"].to_numpy()
    bench = df["bench"].to_numpy()
    to_long = df["to_long"].to_numpy()
    to_short = df["to_short"].to_numpy()
    res["gross_spread"] = _perf(spread, 252.0)
    res["gross_long"] = _perf(top, 252.0)
    res["gross_short_leg"] = _perf(-bot, 252.0)
    res["benchmark_active"] = _perf(bench, 252.0)
    res["excess_long_vs_active"] = _perf(top - bench, 252.0)
    res["net_spread_fee"] = _perf(df["spread_net"].to_numpy(), 252.0)
    res["net_long_fee"] = _perf(df["long_net"].to_numpy(), 252.0)
    res["net_short_leg_fee"] = _perf(df["short_leg_net"].to_numpy(), 252.0)
    res["net_long_excess_fee"] = _perf(df["long_excess_net"].to_numpy(), 252.0)
    res["avg_spread_pct"] = float(spread.mean() * 100)
    res["win_rate"] = float((spread > 0).mean())
    res["avg_TO_long"] = float(to_long.mean())
    res["avg_TO_short"] = float(to_short.mean())
    res["avg_cost_long_pct"] = float(df["cost_long"].mean() * 100)
    res["avg_cost_short_pct"] = float(df["cost_short"].mean() * 100)
    res["avg_cost_spread_pct"] = float(df["cost_spread"].mean() * 100)
    res["n_days"] = int(len(df))
    return res, df


def portfolio_blocks(signal, fwd_h, active, calendar, start, end, block=BLOCK_DAYS):
    dts = np.where(_dates_mask(calendar, start, end))[0]
    idxs = dts[::block]
    recs = []
    prev_top, prev_bot = set(), set()
    for t in idxs:
        if t + block >= len(calendar):
            break
        a = active[:, t] & np.isfinite(signal[:, t]) & np.isfinite(fwd_h[:, t])
        if a.sum() < MIN_STOCKS:
            continue
        idx = np.where(a)[0]
        x = signal[idx, t]
        if np.std(x) == 0:
            continue
        n = len(idx)
        r_ord = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((r_ord - 1) * 5 / n).astype(int), 4)
        y = fwd_h[idx, t]
        qm = [y[q == k].mean() for k in range(5)]
        top, bot, bench = qm[4], qm[0], float(y.mean())
        cur_top = set(idx[q == 4].tolist())
        cur_bot = set(idx[q == 0].tolist())
        long_buy, long_sell = _turnover_sides(prev_top, cur_top)
        short_sell, short_buy = _turnover_sides(prev_bot, cur_bot)
        buy_rate, sell_rate = _fee_rates(calendar[t])
        cost_long = long_buy * buy_rate + long_sell * sell_rate
        cost_short = short_buy * buy_rate + short_sell * sell_rate
        cost_spread = cost_long + cost_short
        recs.append({
            "date": calendar[t], "top": top, "bot": bot, "spread": top - bot, "bench": bench,
            "long_excess": top - bench,
            "turnover_long": max(long_buy, long_sell),
            "turnover_short": max(short_buy, short_sell),
            "turnover_total": max(long_buy, long_sell) + max(short_buy, short_sell),
            "long_buy": long_buy, "long_sell": long_sell,
            "short_buy": short_buy, "short_sell": short_sell,
            "cost_long": cost_long, "cost_short": cost_short, "cost_spread": cost_spread,
            "spread_net": (top - bot) - cost_spread,
            "long_net": top - cost_long,
            "long_excess_net": (top - bench) - cost_long,
            "short_leg_net": -bot - cost_short,
        })
        prev_top, prev_bot = cur_top, cur_bot
    df = pd.DataFrame(recs)
    res = {}
    if df.empty:
        return res, df
    spread = df["spread"].to_numpy()
    top = df["top"].to_numpy()
    bot = df["bot"].to_numpy()
    bench = df["bench"].to_numpy()
    to_long = df["turnover_long"].to_numpy()
    to_short = df["turnover_short"].to_numpy()
    to_total = df["turnover_total"].to_numpy()
    ann_factor = 252.0 / block
    res["gross_spread"] = _perf(spread, ann_factor)
    res["gross_long"] = _perf(top, ann_factor)
    res["gross_short_leg"] = _perf(-bot, ann_factor)
    res["excess_long_vs_active"] = _perf(top - bench, ann_factor)
    res["benchmark_active"] = _perf(bench, ann_factor)
    res["net_spread_fee"] = _perf(df["spread_net"].to_numpy(), ann_factor)
    res["net_long_fee"] = _perf(df["long_net"].to_numpy(), ann_factor)
    res["net_short_leg_fee"] = _perf(df["short_leg_net"].to_numpy(), ann_factor)
    res["net_long_excess_fee"] = _perf(df["long_excess_net"].to_numpy(), ann_factor)
    res["avg_spread_pct"] = float(spread.mean() * 100)
    res["win_rate"] = float((spread > 0).mean())
    res["avg_TO_long"] = float(to_long.mean())
    res["avg_TO_short"] = float(to_short.mean())
    res["avg_turnover_total"] = float(to_total.mean())
    res["avg_cost_long_pct"] = float(df["cost_long"].mean() * 100)
    res["avg_cost_short_pct"] = float(df["cost_short"].mean() * 100)
    res["avg_cost_spread_pct"] = float(df["cost_spread"].mean() * 100)
    res["n_blocks"] = int(len(df))
    return res, df


def _summary_lookup(summary: pd.DataFrame, factor: str, window: str, frequency: str, strategy: str, field: str) -> float:
    sub = summary[
        (summary["factor"] == factor)
        & (summary["window"] == window)
        & (summary["frequency"] == frequency)
        & (summary["strategy"] == strategy)
    ]
    if sub.empty:
        return np.nan
    val = sub.iloc[0].get(field, np.nan)
    return float(val) if pd.notna(val) else np.nan


def _build_scorecard_2023_2026(comp_df: pd.DataFrame, daily_df: pd.DataFrame, block_df: pd.DataFrame) -> pd.DataFrame:
    """把 2023-2026 公平窗口的 IC/ICIR 与组合指标合并为每个因子一行的评分卡。"""
    daily = daily_df[daily_df["window"] == "2023_2026"]
    blocks = block_df[block_df["window"] == "2023_2026"]
    block_freq = f"block_{BLOCK_DAYS}d"
    rows = []
    for f in ALL_SCORECARD_FACTORS:
        c1 = comp_df[(comp_df["factor"] == f) & (comp_df["h"] == 1)]
        c5 = comp_df[(comp_df["factor"] == f) & (comp_df["h"] == 5)]
        if c1.empty or c5.empty:
            continue
        r1, r5 = c1.iloc[0], c5.iloc[0]

        def dv(strategy: str, field: str) -> float:
            return _summary_lookup(daily, f, "2023_2026", "daily", strategy, field)

        def bv(strategy: str, field: str) -> float:
            return _summary_lookup(blocks, f, "2023_2026", block_freq, strategy, field)

        rows.append({
            "factor": f,
            "label": FACTOR_LABELS.get(f, f),
            "group": FACTOR_GROUP.get(f, ""),
            "role": FACTOR_ROLE.get(f, "legacy_control"),
            "window": "2023_2026",
            "start": "2023-01-01",
            "end": SIGNAL_END,
            "n_days": int(r1["n_days"]),
            "avg_active": float(r1["avg_active"]),
            "IC_h1": float(r1["IC"]),
            "ICIR_h1": float(r1["ICIR"]),
            "t_NW_h1": float(r1["t_NW"]),
            "pos_ratio_h1": float(r1["pos_ratio"]),
            "Q5_minus_Q1_h1_pct": float(r1["Q5_minus_Q1_pct"]),
            "IC_h5": float(r5["IC"]),
            "ICIR_h5": float(r5["ICIR"]),
            "t_NW_h5": float(r5["t_NW"]),
            "Q5_minus_Q1_h5_pct": float(r5["Q5_minus_Q1_pct"]),
            "daily_gross_excess_long": dv("excess_long_vs_active", "ann_ret"),
            "daily_gross_sharpe_long_excess": dv("excess_long_vs_active", "sharpe"),
            "daily_gross_mdd_long_excess": dv("excess_long_vs_active", "mdd"),
            "daily_net_excess_long": dv("net_long_excess_fee", "ann_ret"),
            "daily_net_sharpe_long_excess": dv("net_long_excess_fee", "sharpe"),
            "daily_net_mdd_long_excess": dv("net_long_excess_fee", "mdd"),
            "daily_gross_spread": dv("gross_spread", "ann_ret"),
            "daily_gross_sharpe_spread": dv("gross_spread", "sharpe"),
            "daily_net_spread": dv("net_spread_fee", "ann_ret"),
            "daily_net_sharpe_spread": dv("net_spread_fee", "sharpe"),
            "daily_net_mdd_spread": dv("net_spread_fee", "mdd"),
            "daily_avg_TO_long": dv("avg_TO_long", "value"),
            "daily_avg_TO_short": dv("avg_TO_short", "value"),
            "daily_avg_cost_long_pct": dv("avg_cost_long_pct", "value"),
            "daily_avg_cost_spread_pct": dv("avg_cost_spread_pct", "value"),
            "block5_gross_excess_long": bv("excess_long_vs_active", "ann_ret"),
            "block5_gross_sharpe_long_excess": bv("excess_long_vs_active", "sharpe"),
            "block5_gross_mdd_long_excess": bv("excess_long_vs_active", "mdd"),
            "block5_net_excess_long": bv("net_long_excess_fee", "ann_ret"),
            "block5_net_sharpe_long_excess": bv("net_long_excess_fee", "sharpe"),
            "block5_net_mdd_long_excess": bv("net_long_excess_fee", "mdd"),
            "block5_gross_spread": bv("gross_spread", "ann_ret"),
            "block5_gross_sharpe_spread": bv("gross_spread", "sharpe"),
            "block5_net_spread": bv("net_spread_fee", "ann_ret"),
            "block5_net_sharpe_spread": bv("net_spread_fee", "sharpe"),
            "block5_net_mdd_spread": bv("net_spread_fee", "mdd"),
            "block5_avg_TO_long": bv("avg_TO_long", "value"),
            "block5_avg_TO_short": bv("avg_TO_short", "value"),
            "block5_avg_cost_long_pct": bv("avg_cost_long_pct", "value"),
            "block5_avg_cost_spread_pct": bv("avg_cost_spread_pct", "value"),
            "block5_n_blocks": int(round(bv("n_blocks", "value"))) if np.isfinite(bv("n_blocks", "value")) else 0,
        })
    return pd.DataFrame(rows)


def run_portfolios(data: dict, comp_df: pd.DataFrame | None = None):
    calendar, active, fwd, factors = data["calendar"], data["active"], data["fwd"], data["factors"]
    ret1 = fwd[1]
    if comp_df is None:
        comp_df = pd.read_csv(TABLES_DIR / "factor_comparison_2023_2026.csv")

    plans = [
        ("2023_2026", "2023-01-01", SIGNAL_END, ALL_SCORECARD_FACTORS),
        ("full_2022_2026", SIGNAL_START, SIGNAL_END, ATTENTION_FACTORS + SENTIMENT_LEX_FACTORS),
        ("dev_2022_2024", SIGNAL_START, DEV_END, ("NAR_8",)),
        ("holdout_2025_2026", HOLDOUT_START, SIGNAL_END, ("NAR_8",)),
    ]
    daily_rows, block_rows = [], []
    daily_ts_parts, block_ts_parts = [], []

    for wname, st, en, flist in plans:
        for fname in flist:
            mat = _factor_matrix(factors, fname)
            meta = {
                "factor": fname,
                "factor_label": FACTOR_LABELS.get(fname, fname),
                "group": FACTOR_GROUP.get(fname, ""),
                "role": FACTOR_ROLE.get(fname, "legacy_control"),
                "window": wname,
            }

            res, df = portfolio_daily(mat, ret1, active, calendar, st, en)
            for k, v in res.items():
                if isinstance(v, dict):
                    daily_rows.append({**meta, "frequency": "daily", "strategy": k, **v, "n": res["n_days"]})
                else:
                    daily_rows.append({**meta, "frequency": "daily", "strategy": k, "value": v, "n": res["n_days"]})
            if not df.empty:
                d2 = df.copy()
                for col in ("window", "factor", "factor_label", "group"):
                    d2.insert(0, col, meta[col])
                daily_ts_parts.append(d2)

            resb, dfb = portfolio_blocks(mat, fwd[5], active, calendar, st, en, block=BLOCK_DAYS)
            for k, v in resb.items():
                if isinstance(v, dict):
                    block_rows.append({**meta, "frequency": f"block_{BLOCK_DAYS}d", "strategy": k, **v, "n": resb["n_blocks"]})
                else:
                    block_rows.append({**meta, "frequency": f"block_{BLOCK_DAYS}d", "strategy": k, "value": v, "n": resb["n_blocks"]})
            if not dfb.empty:
                b2 = dfb.copy()
                for col in ("window", "factor", "factor_label", "group"):
                    b2.insert(0, col, meta[col])
                block_ts_parts.append(b2)

    daily_df = pd.DataFrame(daily_rows)
    block_df = pd.DataFrame(block_rows)
    daily_df.to_csv(TABLES_DIR / "portfolio_daily_summary.csv", index=False, encoding="utf-8-sig")
    block_df.to_csv(TABLES_DIR / "portfolio_blocks_summary.csv", index=False, encoding="utf-8-sig")
    if daily_ts_parts:
        pd.concat(daily_ts_parts, ignore_index=True).to_csv(
            TABLES_DIR / "portfolio_daily_timeseries.csv", index=False, encoding="utf-8-sig"
        )
    if block_ts_parts:
        pd.concat(block_ts_parts, ignore_index=True).to_csv(
            TABLES_DIR / "portfolio_blocks_timeseries.csv", index=False, encoding="utf-8-sig"
        )

    scorecard = _build_scorecard_2023_2026(comp_df, daily_df, block_df)
    scorecard.to_csv(TABLES_DIR / "factor_scorecard_2023_2026.csv", index=False, encoding="utf-8-sig")

    print("\n[因子评分卡 2023-2026：核心因子；IC 与组合统一口径]")
    show = scorecard[scorecard["role"] == "core"][[
        "factor", "IC_h1", "ICIR_h1", "t_NW_h1",
        "daily_gross_excess_long", "daily_net_excess_long", "daily_net_sharpe_long_excess",
        "block5_gross_excess_long", "block5_net_excess_long", "block5_net_sharpe_long_excess",
    ]].copy()
    for c in ["daily_gross_excess_long", "daily_net_excess_long", "block5_gross_excess_long", "block5_net_excess_long"]:
        show[c] = show[c] * 100.0
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    print("\n[NAR_8 分期组合：全样本 / 开发期 / 复核期，统一费率]")
    cols = ["window", "factor", "strategy", "ann_ret", "ann_vol", "sharpe", "mdd"]
    sub = daily_df[(daily_df["factor"] == "NAR_8") & (daily_df["strategy"].isin(
        ["gross_spread", "net_spread_fee", "excess_long_vs_active", "net_long_excess_fee"]
    ))]
    s = sub[cols].copy()
    for c in ["ann_ret", "ann_vol", "mdd"]:
        s[c] = s[c] * 100.0
    print(s.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    return daily_df, block_df, scorecard


# ---------------------------------------------------------------------------
# 5) 安慰剂检验：日内打乱因子排名，保留因子分布与收益分布
# ---------------------------------------------------------------------------
def run_placebo(data: dict) -> pd.DataFrame:
    calendar, active, fwd, factors = data["calendar"], data["active"], data["fwd"], data["factors"]
    nar = factors["NAR_8"]
    dts = np.where(_dates_mask(calendar, HOLDOUT_START, SIGNAL_END))[0]
    rng = np.random.default_rng(PLACEBO_SEED)
    B = PLACEBO_B
    obs_sum = 0.0
    null_sum = np.zeros(B, dtype=np.float64)
    n_days = 0
    for t in dts:
        a = active[:, t] & np.isfinite(nar[:, t]) & np.isfinite(fwd[1][:, t])
        if a.sum() < MIN_STOCKS:
            continue
        x = nar[a, t]
        y = fwd[1][a, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        rx = rankdata(x)
        ry = rankdata(y)
        rxc = rx - rx.mean()
        ryc = ry - ry.mean()
        nx = np.linalg.norm(rxc)
        ny = np.linalg.norm(ryc)
        if nx == 0 or ny == 0:
            continue
        ic = float((rxc * ryc).sum() / (nx * ny))
        if not np.isfinite(ic):
            continue
        obs_sum += ic
        n_days += 1
        rxn = rxc / nx
        ryn = ryc / ny
        # 生成 B 个随机排列
        perm = rng.random((B, len(rxn))).argsort(axis=1)
        null_sum += rxn[perm] @ ryn
    if n_days == 0:
        raise RuntimeError("placebo 检验没有有效交易日")
    obs_mean = obs_sum / n_days
    null_means = null_sum / n_days
    p_value = float((1 + np.sum(np.abs(null_means) >= abs(obs_mean))) / (B + 1))
    out = pd.DataFrame([
        ("window", f"{HOLDOUT_START}~{SIGNAL_END}"),
        ("h", 1),
        ("n_days", n_days),
        ("B", B),
        ("seed", PLACEBO_SEED),
        ("observed_mean_IC", obs_mean),
        ("null_mean_IC", float(null_means.mean())),
        ("null_sd_of_mean_IC", float(null_means.std(ddof=1))),
        ("placebo_p_two_sided", p_value),
        ("min_null_mean_IC", float(null_means.min())),
        ("max_null_mean_IC", float(null_means.max())),
    ], columns=["metric", "value"])
    out.to_csv(TABLES_DIR / "placebo_test.csv", index=False, encoding="utf-8-sig")
    print(f"\n[安慰剂检验 留出期 h=1] days={n_days}, obs mean IC={obs_mean:+.4f}, "
          f"null mean={null_means.mean():+.5f}, null sd of mean={null_means.std(ddof=1):.5f}, "
          f"two-sided p={p_value:.4f} (B={B})")
    return out


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_panel()
    data["controls"] = build_controls(data["prices"], data["calendar"], data["codes"])

    # 日频市场新闻表（供作图）由 data_audit 生成；这里另存一份基于最终面板的检查
    timing_df, comp_df = run_factor_comparisons(data)
    nar_res = run_nar_main(data)
    corr_df, fm_df = run_correlations_and_fm(data)
    cross_df = run_factor_cross_corr(data)
    daily_df, block_df, scorecard = run_portfolios(data, comp_df)
    placebo_df = run_placebo(data)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_signal_days": int(len(data["calendar"])),
        "active_mean": float(data["active"].sum(axis=0).mean()),
        "return_convention": "open-to-open: fwd_h[t] = open[t+h]/open[t] - 1 (entry at mapped trade date open, exit at open t+h)",
        "controls_timing": "all price controls based on t-1 close, available before t open",
        "cost_model": {
            "commission_bps": COMMISSION_BPS,
            "slippage_bps": SLIPPAGE_BPS,
            "stamp_duty_bps_before": STAMP_DUTY_BPS_BEFORE,
            "stamp_duty_bps_after": STAMP_DUTY_BPS_AFTER,
            "stamp_duty_switch_date": STAMP_DUTY_SWITCH_DATE,
            "buy_cost_bps": BUY_COST_BPS,
            "sell_cost_bps_before": SELL_COST_BPS_BEFORE,
            "sell_cost_bps_after": SELL_COST_BPS_AFTER,
            "short_borrow_fee_included": False,
            "turnover_method": "buy/sell turnover separated per rebalance; short opening is sell side",
        },
    }
    with open(FACTOR_V2_DIR / "evaluation_meta.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\n评估完成，耗时 {summary['elapsed_sec']}s；表格保存在 {TABLES_DIR}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
