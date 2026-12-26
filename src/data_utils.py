"""数据读取、交易日映射与矩阵构造等公共工具。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CACHE_DIR,
    NEWS_EMBED_CACHE,
    NEWS_SAMPLE_END,
    NEWS_SAMPLE_START,
    OPEN_PRICE_CACHE,
    PRICE_CACHE,
    PROCESSED_DIR,
    SIGNAL_END,
    SIGNAL_START,
)


def read_processed_files() -> pd.DataFrame:
    """按文件名顺序拼接 data/processed_data 下全部日频 CSV。

    保持与旧版 `calculate_factor.py` 完全相同的读取顺序，便于与历史句向量缓存逐行对齐。
    """
    files = sorted(Path(PROCESSED_DIR).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"未找到处理后新闻文件：{PROCESSED_DIR}")

    dfs = []
    for f in files:
        dfs.append(
            pd.read_csv(
                f,
                usecols=["title", "content", "time", "related_code"],
                dtype=str,
                keep_default_na=False,
            )
        )
    df = pd.concat(dfs, ignore_index=True)
    df["related_code"] = df["related_code"].str.strip()
    return df


def sample_before_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """筛选建模样本：有股票映射、时间在样本区间内。保留重复行以对齐句向量缓存。"""
    dt = pd.to_datetime(df["time"], errors="coerce")
    mask = (
        (df["related_code"] != "")
        & dt.notna()
        & (dt >= pd.Timestamp(NEWS_SAMPLE_START))
        & (dt <= pd.Timestamp(NEWS_SAMPLE_END))
    )
    out = df.loc[mask].copy().reset_index(drop=True)
    out["dt"] = pd.to_datetime(out["time"])
    return out


def load_news_with_embeddings():
    """读取建模样本并加载与其逐行对齐的 BGE 句向量，同时去掉完全重复的标题-时间-代码记录。

    Returns
    -------
    news : DataFrame
        去重后的新闻明细，含 `dt`, `trade_date`, `lex_net`, `proto`, `cls_score` 等列（由上层追加）。
    emb : np.ndarray
        与 news 行对齐的 float32 句向量。
    audit : dict
        样本与去重的计数信息。
    """
    raw = read_processed_files()
    pre = sample_before_dedup(raw)
    emb_all = np.load(NEWS_EMBED_CACHE, mmap_mode="r")
    if emb_all.shape[0] != len(pre):
        raise ValueError(
            f"句向量缓存行数 {emb_all.shape[0]} 与样本行数 {len(pre)} 不一致，"
            "请检查 processed_data 与 news_embeddings.npy 是否来自同一批新闻。"
        )
    keep = ~pre.duplicated(subset=["title", "time", "related_code"], keep="first")
    news = pre.loc[keep].copy().reset_index(drop=True)
    emb = np.asarray(emb_all[np.where(keep.values)[0]], dtype=np.float32)
    audit = {
        "sample_rows_before_dedup": int(len(pre)),
        "duplicate_rows_removed": int((~keep).sum()),
        "sample_rows_after_dedup": int(len(news)),
        "unique_codes_raw": int(news["related_code"].nunique()),
    }
    return news, emb, audit


def _read_price_cache(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices = prices.sort_index()
    prices.columns = [str(c).zfill(6) for c in prices.columns]
    return prices


def load_prices() -> pd.DataFrame:
    """读取前复权收盘价缓存（用于价格控制变量等）。"""
    return _read_price_cache(PRICE_CACHE)


def load_open_prices() -> pd.DataFrame:
    """读取前复权开盘价缓存（用于开盘到开盘前向收益）。"""
    prices = _read_price_cache(OPEN_PRICE_CACHE)
    return prices.where(prices > 0)


def signal_calendar(prices: pd.DataFrame) -> pd.DatetimeIndex:
    return prices.index[(prices.index >= pd.Timestamp(SIGNAL_START)) & (prices.index <= pd.Timestamp(SIGNAL_END))]


def map_trade_date(dt: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    """把新闻发布时间按统一 T+1 规则映射到可交易的交易日。

    规则：无论发布自然日当天何时发布，均计入严格晚于发布自然日的第一个交易日。
    若映射结果晚于 calendar 的最后一个交易日，返回 NaT。
    """
    dates = dt.dt.normalize().to_numpy()
    cal = calendar.to_numpy()
    nxt = np.searchsorted(cal, dates, side="right")
    out = np.full(len(dt), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = nxt < len(cal)
    out[ok] = cal[nxt[ok]]
    return out


def build_matrix(
    df: pd.DataFrame,
    codes: list[str],
    calendar: pd.DatetimeIndex,
    val_col: str,
    agg: str = "sum",
) -> np.ndarray:
    """按 (related_code, trade_date) 聚合，返回 [codes x calendar] 矩阵，缺失填 0。"""
    d = df[["related_code", "trade_date", val_col]].dropna()
    d = d[d["trade_date"].notna()]
    if d.empty:
        return np.zeros((len(codes), len(calendar)), dtype=np.float64)
    if agg == "sum":
        g = d.groupby(["related_code", "trade_date"])[val_col].sum()
    elif agg == "count":
        g = d.groupby(["related_code", "trade_date"])[val_col].count()
    elif agg == "mean":
        g = d.groupby(["related_code", "trade_date"])[val_col].mean()
    else:
        raise ValueError(f"unsupported agg: {agg}")
    pivot = g.unstack("trade_date").reindex(index=codes, columns=calendar).fillna(0.0)
    return pivot.to_numpy(dtype=np.float64)


def ema(mat: np.ndarray, decay: float, gain: float) -> np.ndarray:
    """按列（时间）递推 EMA，首日初始化为 gain * 当日信号。"""
    fac = np.zeros_like(mat, dtype=np.float64)
    if mat.shape[1] == 0:
        return fac
    fac[:, 0] = gain * mat[:, 0]
    for t in range(1, mat.shape[1]):
        fac[:, t] = decay * fac[:, t - 1] + gain * mat[:, t]
    return fac


def forward_returns(open_prices: pd.DataFrame, calendar: pd.DatetimeIndex, horizons=(1, 5, 10)) -> dict[int, np.ndarray]:
    """前向收益矩阵（开盘到开盘）：fwd[h][code_idx, date_idx] = open_{t+h}/open_t - 1。

    t 日为新闻映射交易日（T+1），在该日开盘买入，t+h 日开盘卖出或换仓。
    """
    out: dict[int, np.ndarray] = {}
    for h in horizons:
        f = (open_prices.shift(-h) / open_prices - 1.0).reindex(index=calendar)
        out[h] = f.to_numpy(dtype=np.float64).T
    return out
