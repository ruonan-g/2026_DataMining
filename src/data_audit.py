"""数据审计：原始新闻、清洗映射、时点修正、股票池与活跃样本统计。

输出（data/results/tables/）：
- data_audit_summary.csv：全部审计指标；
- news_by_year.csv：分年度新闻与映射统计；
- stock_day_article_dist.csv：同一股票同一交易日新闻条数分布；
- daily_market_news.csv：逐交易日新闻条数与活跃股票数。

运行：python src/data_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ACTIVE_LOOKBACK, RAW_DIR, SIGNAL_END, SIGNAL_START, TABLES_DIR
from data_utils import (
    build_matrix,
    forward_returns,
    load_prices,
    map_trade_date,
    read_processed_files,
    sample_before_dedup,
    signal_calendar,
)


def _raw_yearly_counts() -> pd.DataFrame:
    rows = []
    for f in sorted(Path(RAW_DIR).glob("*财联社历史新闻.csv")):
        df = pd.read_csv(f, usecols=["title", "time"], dtype=str, keep_default_na=False)
        rows.append(
            {
                "year": int(f.name[:4]),
                "raw_rows": len(df),
                "raw_dup_title_time": int(df.duplicated(subset=["title", "time"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_audit() -> dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    calendar = signal_calendar(prices)
    codes = prices.columns.tolist()
    code_set = set(codes)

    df = read_processed_files()
    df["dt"] = pd.to_datetime(df["time"], errors="coerce")
    df["is_mapped"] = df["related_code"] != ""
    processed_total = len(df)
    mapped_total = int(df["is_mapped"].sum())
    after_close_all = float((df["dt"].dt.time >= pd.Timestamp("2000-01-01 15:00").time()).mean())

    pre = sample_before_dedup(df)
    dup_mask = pre.duplicated(subset=["title", "time", "related_code"], keep="first")
    news = pre.loc[~dup_mask].copy().reset_index(drop=True)
    news["year"] = news["dt"].dt.year

    # 时点映射（使用完整价格日历，便于识别映射到信号区间之外的记录）
    td = pd.to_datetime(map_trade_date(news["dt"], prices.index))
    news["trade_date"] = td
    in_price = news["related_code"].isin(code_set)
    in_calendar = td.notna() & td.isin(calendar)
    modelling = in_price & in_calendar

    same_day = td.notna() & (td == news["dt"].dt.normalize())
    after_close_sample = float((news["dt"].dt.time >= pd.Timestamp("2000-01-01 15:00").time()).mean())

    news_model = news.loc[modelling].copy()
    # build_matrix 需要数值列，构造计数列
    news_model["__one__"] = 1.0
    cnt = build_matrix(news_model, codes, calendar, "__one__", "sum")
    active = pd.DataFrame(cnt.T).rolling(ACTIVE_LOOKBACK, min_periods=1).sum().T.to_numpy() > 0
    active_n = active.sum(axis=0)

    stock_day = news_model.groupby(["trade_date", "related_code"]).size()
    daily_total = news_model.groupby("trade_date").size().reindex(calendar, fill_value=0)

    raw_tbl = _raw_yearly_counts()
    raw_total = int(raw_tbl["raw_rows"].sum())

    # 分年度表
    year_rows = []
    for y in sorted(news["year"].unique()):
        m = news["year"] == y
        processed_y = df["dt"].dt.year == y
        mm = m & in_price & in_calendar
        year_rows.append(
            {
                "year": int(y),
                "processed_rows": int(processed_y.sum()),
                "processed_mapped_rows": int((processed_y & df["is_mapped"]).sum()),
                "sample_rows_dedup": int(m.sum()),
                "model_news_rows": int(mm.sum()),
                "unique_codes_model": int(news.loc[mm, "related_code"].nunique()),
                "after_close_share": float((news.loc[m, "dt"].dt.time >= pd.Timestamp("2000-01-01 15:00").time()).mean()),
                "active_codes_mean": float(active_n[calendar.year == y].mean()),
            }
        )
    year_df = pd.DataFrame(year_rows)
    year_df.to_csv(TABLES_DIR / "news_by_year.csv", index=False, encoding="utf-8-sig")

    # 同股同日新闻条数分布
    vc = stock_day.value_counts().sort_index()
    dist = pd.DataFrame({"n_articles_per_stock_day": vc.index.astype(int), "n_stock_days": vc.values.astype(int)})
    dist["share_stock_days"] = dist["n_stock_days"] / dist["n_stock_days"].sum()
    dist["cum_share"] = dist["share_stock_days"].cumsum()
    dist.to_csv(TABLES_DIR / "stock_day_article_dist.csv", index=False, encoding="utf-8-sig")

    # 每日市场新闻与活跃股票数
    daily = pd.DataFrame(
        {
            "date": calendar,
            "n_news_model": daily_total.values.astype(int),
            "n_codes_news_today": (cnt > 0).sum(axis=0).astype(int),
            "n_active_codes": active_n.astype(int),
        }
    )
    daily.to_csv(TABLES_DIR / "daily_market_news.csv", index=False, encoding="utf-8-sig")

    spike_date = calendar[int(np.argmax(daily_total.values))]
    summary_rows = [
        ("raw_files_years", int(len(raw_tbl)), "data/rawdata 下 5 个年度财联社新闻文件"),
        ("raw_total_rows", raw_total, "原始新闻总行数"),
        ("processed_total_rows", processed_total, "处理后新闻总行数（2022-01-02 ~ 2026-12-08）"),
        ("processed_mapped_rows", mapped_total, "related_code 非空的行数"),
        ("processed_mapping_coverage", mapped_total / processed_total, "映射覆盖率"),
        ("processed_min_time", str(df["dt"].min()), "处理后最早时间"),
        ("processed_max_time", str(df["dt"].max()), "处理后最晚时间"),
        ("processed_after_close_share", after_close_all, "全部处理后新闻中 15:00 及以后发布的占比"),
        ("sample_rows_before_dedup", int(len(pre)), "样本区间（2022-01-01~2026-08-08）且 related_code 非空"),
        ("sample_duplicate_rows_removed", int(dup_mask.sum()), "标题+时间+代码完全重复行（保留首条）"),
        ("sample_rows_after_dedup", int(len(news)), "去重后的建模样本"),
        ("sample_unique_codes", int(news["related_code"].nunique()), "去重样本涉及股票代码数"),
        ("sample_after_close_share", after_close_sample, "样本中 15:00 及以后发布占比"),
        ("sample_mapped_same_day", int(same_day.sum()), "交易日 15:00 前发布，可计入当日因子"),
        ("sample_mapped_next_day", int((~same_day).sum()), "15:00 后或非交易日发布，计入下一交易日"),
        ("sample_mapped_outside_signal", int((~in_calendar).sum()), "映射到 2026-08-07 之后（信号区间外，剔除）"),
        ("price_universe_codes", len(codes), "价格缓存股票池（当前在市沪深 A 股，不含北交所/已退市）"),
        ("sample_rows_in_price_universe", int(in_price.sum()), "样本中属于价格股票池的新闻数"),
        ("sample_share_in_price_universe", float(in_price.mean()), "样本中属于价格股票池的占比"),
        ("model_news_rows", int(len(news_model)), "最终进入因子矩阵的新闻数（价格池且信号区间内）"),
        ("stock_day_count", int(len(stock_day)), "最终样本的股票-交易日观测数"),
        ("stock_day_mean", float(stock_day.mean()), "平均每只股票每活跃日新闻条数"),
        ("stock_day_median", float(stock_day.median()), "中位数"),
        ("stock_day_p95", float(stock_day.quantile(0.95)), "95% 分位数"),
        ("stock_day_max", int(stock_day.max()), "最大值"),
        ("active_codes_mean", float(active_n.mean()), "活跃股票池均值（过去 5 个交易日内有映射新闻）"),
        ("active_codes_min", int(active_n.min()), f"最小值，日期 {calendar[int(np.argmin(active_n))].date()}"),
        ("active_codes_max", int(active_n.max()), f"最大值，日期 {calendar[int(np.argmax(active_n))].date()}"),
        ("daily_news_mean", float(daily_total.mean()), "平均每个交易日映射新闻条数（价格池）"),
        ("daily_news_median", float(daily_total.median()), "中位数"),
        ("daily_news_max", int(daily_total.max()), f"最大值，日期 {spike_date.date()}"),
        ("signal_days", int(len(calendar)), f"信号区间 {SIGNAL_START} ~ {SIGNAL_END} 交易日数"),
        ("price_days", int(len(prices)), f"价格缓存交易日数 {prices.index.min().date()} ~ {prices.index.max().date()}"),
        ("price_missing_share", float(prices.isna().mean().mean()), "价格矩阵缺失值占比"),
    ]
    audit_df = pd.DataFrame(summary_rows, columns=["metric", "value", "note"])
    audit_df.to_csv(TABLES_DIR / "data_audit_summary.csv", index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("数据审计摘要")
    print("=" * 72)
    for _, r in audit_df.iterrows():
        v = r["value"]
        is_ratio = (
            isinstance(v, float)
            and 0 <= v <= 1
            and ("share" in r["metric"] or "coverage" in r["metric"])
        )
        if is_ratio:
            print(f"{r['metric']:<38s} {v:>10.4f}   {r['note']}")
        else:
            print(f"{r['metric']:<38s} {str(v):>10s}   {r['note']}")
    print("\n分年度统计：")
    print(year_df.to_string(index=False))
    print(f"\n同股同日新闻条数分布：\n{dist.head(8).to_string(index=False)}")
    print(f"\n表格已保存到：{TABLES_DIR}")

    return {
        "audit": audit_df,
        "yearly": year_df,
        "stock_day_dist": dist,
        "daily": daily,
        "news_model_count": int(len(news_model)),
        "raw_total": raw_total,
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_audit()
