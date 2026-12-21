"""因子评估：IC、分组、稳健性、Fama-MacBeth、组合回测与安慰剂检验。

所有因子均按“高值 = 预期高收益”统一方向：NAR 高表示近期新闻关注度低（关注度反转）。
评价口径：
- 主样本：活跃股票池 = 过去 5 个交易日内至少有一条映射到该股票的价格池新闻；
- 因子比较的公开窗口：2023-01-01 ~ 2026-08-07（弱监督情绪因子 2023 年起有样本外值）；
- NAR 主检验同时报告全样本、开发期 2022-2024、留出期 2025-2026 与分年度结果；2025-2026 曾参与 δ=0.8 选择，仅作复核/稳健性窗口；
- IC 为日度 RankIC（Spearman）；NW t 为 Newey-West HAC t 值，滞后阶数 = max(h, 1)；
- 组合成本：多空价差按总换手 (to_long+to_short) 扣；多头与多头超额只按多头换手 to_long 扣（含 5 日分块）；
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
    ACTIVE_LOOKBACK,
    BLOCK_DAYS,
    COST_BPS_LIST,
    DEV_END,
    FACTOR_V2_DIR,
    FM_MIN_STOCKS,
    HOLDOUT_START,
    HORIZONS,
    MIN_STOCKS,
    NAR_DECAY,
    NAR_GAIN,
    PLACEBO_B,
    PLACEBO_SEED,
    SIGNAL_END,
    SIGNAL_START,
    TABLES_DIR,
)
from data_utils import ema, forward_returns, load_prices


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
    fwd = forward_returns(prices, calendar, HORIZONS)
    return {
        "codes": codes,
        "calendar": calendar,
        "factors": factors,
        "cnt": cnt,
        "active": active,
        "prices": prices,
        "fwd": fwd,
    }


def build_controls(prices: pd.DataFrame, calendar: pd.DatetimeIndex, codes: list[str]) -> dict[str, np.ndarray]:
    ret1 = prices.pct_change(fill_method=None)
    ret5 = prices / prices.shift(5) - 1.0
    ret20 = prices / prices.shift(20) - 1.0
    vol20 = ret1.rolling(20, min_periods=15).std()
    logp = np.log(prices)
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


# ---------------------------------------------------------------------------
# 4) 组合回测（日频再平衡 + 5 日分块再平衡）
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


def _turnover_equal(prev: set, cur: set) -> float:
    """等权组合的单边换手率：0.5 * sum_i |w_cur,i - w_prev,i|。"""
    if not prev:
        return 1.0
    n_prev, n_cur = len(prev), len(cur)
    common = len(prev & cur)
    diff = (n_prev - common) / n_prev + (n_cur - common) / n_cur + common * abs(1.0 / n_cur - 1.0 / n_prev)
    return 0.5 * diff


def portfolio_daily(signal, daily_ret, active, calendar, start, end, cost_bps_list=COST_BPS_LIST):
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
        to_long = _turnover_equal(prev_top, cur_top)
        to_short = _turnover_equal(prev_bot, cur_bot)
        recs.append({
            "date": calendar[t], "top": top, "bot": bot, "spread": top - bot, "bench": bench,
            "to_long": to_long, "to_short": to_short, "long_excess": top - bench,
            "Q1_pct": qm[0] * 100, "Q2_pct": qm[1] * 100, "Q3_pct": qm[2] * 100,
            "Q4_pct": qm[3] * 100, "Q5_pct": qm[4] * 100,
        })
        prev_top, prev_bot = cur_top, cur_bot
    df = pd.DataFrame(recs)
    res = {}
    if df.empty:
        return res, df
    top = df["top"].to_numpy()
    bot = df["bot"].to_numpy()
    bench = df["bench"].to_numpy()
    spread = df["spread"].to_numpy()
    to_long = df["to_long"].to_numpy()
    to_short = df["to_short"].to_numpy()
    res["gross_spread"] = _perf(spread, 252.0)
    res["gross_long"] = _perf(top, 252.0)
    res["gross_short_leg"] = _perf(-bot, 252.0)
    res["benchmark_active"] = _perf(bench, 252.0)
    res["excess_long_vs_active"] = _perf(top - bench, 252.0)
    res["avg_spread_pct"] = float(spread.mean() * 100)
    res["win_rate"] = float((spread > 0).mean())
    res["avg_TO_long"] = float(to_long.mean())
    res["avg_TO_short"] = float(to_short.mean())
    res["n_days"] = int(len(df))
    for c in cost_bps_list:
        cc = c / 10000.0
        res[f"net_spread_cost{c}bps"] = _perf(spread - cc * (to_long + to_short), 252.0)
        res[f"net_long_cost{c}bps"] = _perf(top - cc * to_long, 252.0)
        res[f"net_long_excess_cost{c}bps"] = _perf((top - bench) - cc * to_long, 252.0)
    return res, df


def portfolio_blocks(signal, fwd_h, active, calendar, start, end, block=BLOCK_DAYS, cost_bps_list=COST_BPS_LIST):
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
        to_long = _turnover_equal(prev_top, cur_top)
        to_short = _turnover_equal(prev_bot, cur_bot)
        to_total = to_long + to_short
        recs.append({
            "date": calendar[t], "top": top, "bot": bot, "spread": top - bot, "bench": bench,
            "turnover_long": to_long, "turnover_short": to_short, "turnover_total": to_total,
            "long_excess": top - bench,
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
    res["avg_spread_pct"] = float(spread.mean() * 100)
    res["win_rate"] = float((spread > 0).mean())
    res["avg_TO_long"] = float(to_long.mean())
    res["avg_TO_short"] = float(to_short.mean())
    res["avg_turnover_total"] = float(to_total.mean())
    res["n_blocks"] = int(len(df))
    for c in cost_bps_list:
        cc = c / 10000.0
        res[f"net_spread_cost{c}bps"] = _perf(spread - cc * to_total, ann_factor)
        res[f"net_long_cost{c}bps"] = _perf(top - cc * to_long, ann_factor)
        res[f"net_long_excess_cost{c}bps"] = _perf((top - bench) - cc * to_long, ann_factor)
    return res, df


def run_portfolios(data: dict):
    calendar, active, fwd, factors = data["calendar"], data["active"], data["fwd"], data["factors"]
    nar = factors["NAR_8"]
    ret1 = fwd[1]
    rows = []
    windows = [("full_2022_2026", SIGNAL_START, SIGNAL_END), ("dev_2022_2024", SIGNAL_START, DEV_END), ("holdout_2025_2026", HOLDOUT_START, SIGNAL_END)]
    daily_ts_full = None
    for wname, st, en in windows:
        res, df = portfolio_daily(nar, ret1, active, calendar, st, en, cost_bps_list=COST_BPS_LIST)
        for k, v in res.items():
            if isinstance(v, dict):
                rows.append({"frequency": "daily", "window": wname, "strategy": k, **v, "n": res["n_days"]})
            else:
                rows.append({"frequency": "daily", "window": wname, "strategy": k, "value": v, "n": res["n_days"]})
        if wname == "full_2022_2026":
            daily_ts_full = df.copy()
            for c in [0, 5, 10, 20]:
                cc = c / 10000.0
                daily_ts_full[f"spread_net{c}bps"] = df["spread"] - cc * (df["to_long"] + df["to_short"])
                daily_ts_full[f"long_excess_net{c}bps"] = df["long_excess"] - cc * df["to_long"]
    daily_df = pd.DataFrame(rows)
    daily_df.to_csv(TABLES_DIR / "portfolio_daily_summary.csv", index=False, encoding="utf-8-sig")
    if daily_ts_full is not None:
        daily_ts_full.to_csv(TABLES_DIR / "portfolio_daily_timeseries.csv", index=False, encoding="utf-8-sig")

    block_rows = []
    block_ts_full = None
    for wname, st, en in windows:
        res, df = portfolio_blocks(nar, fwd[5], active, calendar, st, en, block=BLOCK_DAYS, cost_bps_list=COST_BPS_LIST)
        for k, v in res.items():
            if isinstance(v, dict):
                block_rows.append({"frequency": f"block_{BLOCK_DAYS}d", "window": wname, "strategy": k, **v, "n": res["n_blocks"]})
            else:
                block_rows.append({"frequency": f"block_{BLOCK_DAYS}d", "window": wname, "strategy": k, "value": v, "n": res["n_blocks"]})
        if wname == "full_2022_2026":
            block_ts_full = df.copy()
            for c in [0, 5, 10, 20]:
                cc = c / 10000.0
                block_ts_full[f"spread_net{c}bps"] = df["spread"] - cc * df["turnover_total"]
                block_ts_full[f"excess_long_net{c}bps"] = df["long_excess"] - cc * df["turnover_long"]
    block_df = pd.DataFrame(block_rows)
    block_df.to_csv(TABLES_DIR / "portfolio_blocks_summary.csv", index=False, encoding="utf-8-sig")
    if block_ts_full is not None:
        block_ts_full.to_csv(TABLES_DIR / "portfolio_blocks_timeseries.csv", index=False, encoding="utf-8-sig")

    print("\n[组合回测 日频，全样本]")
    for strat in ["gross_spread", "gross_long", "gross_short_leg", "benchmark_active", "excess_long_vs_active",
                  "net_spread_cost5bps", "net_spread_cost10bps", "net_long_cost5bps", "net_long_cost10bps",
                  "avg_spread_pct", "win_rate", "avg_TO_long", "avg_TO_short", "n_days"]:
        sub = daily_df[(daily_df.frequency == "daily") & (daily_df.window == "full_2022_2026") & (daily_df.strategy == strat)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        if "ann_ret" in sub.columns and pd.notna(r.get("ann_ret")):
            print(f"{strat:>26s}: annRet={r.ann_ret*100:+7.2f}% vol={r.ann_vol*100:6.2f}% sharpe={r.sharpe:+.2f} mdd={r.mdd*100:6.2f}%")
        else:
            print(f"{strat:>26s}: {r['value']:.4f}")
    print("\n[组合回测 5 日分块，全样本 / 留出期]")
    for win in ["full_2022_2026", "holdout_2025_2026"]:
        for strat in ["gross_spread", "net_spread_cost10bps", "net_long_cost10bps", "net_long_excess_cost10bps",
                      "avg_TO_long", "avg_TO_short", "avg_turnover_total", "n_blocks"]:
            sub = block_df[(block_df.window == win) & (block_df.strategy == strat)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if "ann_ret" in sub.columns and pd.notna(r.get("ann_ret")):
                print(f"{win:>18s} {strat:>20s}: annRet={r.ann_ret*100:+7.2f}% vol={r.ann_vol*100:6.2f}% sharpe={r.sharpe:+.2f} mdd={r.mdd*100:6.2f}%")
            else:
                print(f"{win:>18s} {strat:>20s}: {r['value']:.4f}")
    return daily_df, block_df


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
    daily_df, block_df = run_portfolios(data)
    placebo_df = run_placebo(data)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_signal_days": int(len(data["calendar"])),
        "active_mean": float(data["active"].sum(axis=0).mean()),
    }
    with open(FACTOR_V2_DIR / "evaluation_meta.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\n评估完成，耗时 {summary['elapsed_sec']}s；表格保存在 {TABLES_DIR}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
