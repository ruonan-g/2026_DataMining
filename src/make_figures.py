"""生成研究报告所需图表（data/results/figures）。

输入：data/results/tables 下的评估结果表、data/factor_v2 下的因子面板与新闻得分。
运行：python src/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FACTOR_V2_DIR, FIGURE_FONT, FIGURES_DIR, HOLDOUT_START, TABLES_DIR


plt.rcParams.update(
    {
        "font.sans-serif": [FIGURE_FONT, "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 170,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

COLORS = {
    "blue": "#2f5d8a",
    "orange": "#d9822b",
    "green": "#3a7d44",
    "red": "#b6423c",
    "purple": "#7a5ea8",
    "gray": "#8a8f98",
}


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def fig01_data_overview():
    df = pd.read_csv(TABLES_DIR / "daily_market_news.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax = axes[0]
    ax.plot(df["date"], df["n_news_model"], color=COLORS["blue"], lw=0.8, alpha=0.55, label="每日映射新闻数")
    ax.plot(df["date"], df["n_news_model"].rolling(20, min_periods=5).mean(), color=COLORS["orange"], lw=1.6, label="20 日移动平均")
    spike_idx = int(df["n_news_model"].idxmax())
    spike = df.loc[spike_idx]
    ax.annotate(f"峰值 {spike.date.date()}: {int(spike.n_news_model)} 条", xy=(spike.date, spike.n_news_model),
                xytext=(spike.date - pd.Timedelta(days=430), 850),
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=0.8), fontsize=9)
    ax.set_ylabel("新闻条数")
    ax.set_title("图 1  数据概览：映射到价格池的每日新闻数与活跃股票数（2022-01-04 ~ 2026-08-07）")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax.axvspan(pd.Timestamp(HOLDOUT_START), df["date"].max(), color=COLORS["gray"], alpha=0.08)
    ax.text(pd.Timestamp(HOLDOUT_START) + pd.Timedelta(days=20), ax.get_ylim()[1] * 0.80, "留出期", color=COLORS["gray"], fontsize=9)

    ax2 = axes[1]
    ax2.plot(df["date"], df["n_active_codes"], color=COLORS["green"], lw=1.2, label="活跃股票数（过去 5 个交易日内有映射新闻）")
    ax2.fill_between(df["date"], 0, df["n_active_codes"], color=COLORS["green"], alpha=0.12)
    ax2.axvspan(pd.Timestamp(HOLDOUT_START), df["date"].max(), color=COLORS["gray"], alpha=0.08)
    ax2.set_ylabel("股票数")
    ax2.set_xlabel("日期")
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    _save(fig, "fig01_data_overview.png")


def fig02_prototype_diagnostics():
    pairs = pd.read_csv(TABLES_DIR / "prototype_pair_cosines.csv")
    news = pd.read_pickle(FACTOR_V2_DIR / "news_scores.pkl")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.bar(pairs["pair_index"], pairs["pos_neg_cosine"], color=COLORS["blue"], alpha=0.8, width=0.75)
    ax.axhline(pairs["pos_neg_cosine"].mean(), color=COLORS["orange"], ls="--", lw=1.4,
               label=f"均值 {pairs['pos_neg_cosine'].mean():.3f}")
    ax.axhline(0.8, color=COLORS["gray"], ls=":", lw=1.0, label="0.8 参考线")
    imax = int(pairs["pos_neg_cosine"].idxmax())
    ax.annotate(
        f"第 {int(pairs.loc[imax, 'pair_index'])} 组（业绩）\n{pairs.loc[imax, 'pos_neg_cosine']:.3f}",
        xy=(pairs.loc[imax, "pair_index"], pairs.loc[imax, "pos_neg_cosine"]),
        xytext=(pairs.loc[imax, "pair_index"] + 4.5, pairs.loc[imax, "pos_neg_cosine"] - 0.01),
        arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=0.8), fontsize=8.5,
    )
    ax.set_xlabel("原型组编号（1~25）")
    ax.set_ylabel("正/负原型质心余弦相似度")
    ax.set_title("（a）25 组正负原型质心余弦相似度")
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, fontsize=8.5, loc="lower left")

    ax2 = axes[1]
    bins = np.linspace(-0.6, 0.7, 65)
    series = [
        ("weak_pos", "词典弱标签：正面", COLORS["red"]),
        ("weak_neg", "词典弱标签：负面", COLORS["blue"]),
    ]
    for key, lab, col in series:
        vals = news.loc[news["weak_label"] == (1 if key == "weak_pos" else -1), "proto"].to_numpy()
        ax2.hist(vals, bins=bins, density=True, alpha=0.45, color=col, label=f"{lab}（n={len(vals)}）")
    ax2.axvline(0, color="black", lw=0.9, ls="--")
    pos_share = float((news["proto"] > 0).mean())
    ax2.set_title(f"（b）旧原型得分分布：整体为正占比 {pos_share:.1%}")
    ax2.set_xlabel("旧原型情绪得分（方向轴投影）")
    ax2.set_ylabel("密度")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("图 2  旧版 25 组主题原型诊断：正负原型高度相似，得分分布明显右偏", fontsize=12)
    fig.tight_layout()
    _save(fig, "fig02_prototype_diagnostics.png")


def fig03_legacy_vs_corrected():
    df = pd.read_csv(TABLES_DIR / "legacy_timing_audit.csv")
    names = ["LEGACY_as_is", "LEGACY_lag1", "PROTO_corr_ema31", "NAR_8"]
    labels = ["旧因子\n原样（含时点泄漏）", "旧因子\n滞后 1 日", "旧原型\n修正时点", "叙事关注度反转\nNAR"]
    sub = df[(df.universe == "active") & (df.factor.isin(names))]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(names))
    w = 0.26
    for i, h in enumerate([1, 5, 10]):
        vals = [float(sub[(sub.factor == n) & (sub.h == h)]["IC"].iloc[0]) for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=[COLORS["blue"], COLORS["orange"], COLORS["green"]][i],
                      alpha=0.88, label=f"{h} 日")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.0008 if v >= 0 else -0.0020), f"{v:+.4f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RankIC 均值")
    ax.set_title("图 3  时点修正前后因子 RankIC 对比（活跃股票池，2022-01-04 ~ 2026-08-07）")
    ax.legend(title="预测期", frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(-0.004, 0.040)
    fig.tight_layout()
    _save(fig, "fig03_legacy_vs_corrected.png")


def fig04_factor_comparison():
    df = pd.read_csv(TABLES_DIR / "factor_comparison_2023_2026.csv")
    order = ["NAR_8", "NAR_binary", "NAR_5", "NAR_daily", "LEGACY", "LEGACY_lag1",
             "PROTO_corr_ema31", "PROTO_corr_ema5", "LEX_8", "LEX_5", "LEX_daily",
             "CLS_8", "CLS_5", "CLS_daily"]
    label_map = {
        "NAR_8": "NAR（δ=0.8）", "NAR_binary": "NAR（二值）", "NAR_5": "NAR（δ=0.5）",
        "NAR_daily": "NAR（当日）", "LEGACY": "旧因子（原样，泄漏）", "LEGACY_lag1": "旧因子（滞后1日）",
        "PROTO_corr_ema31": "旧原型（修正时点）", "PROTO_corr_ema5": "旧原型（δ=0.5，修正）",
        "LEX_8": "词典情绪（δ=0.8）", "LEX_5": "词典情绪（δ=0.5）", "LEX_daily": "词典情绪（当日）",
        "CLS_8": "弱监督情绪（δ=0.8）", "CLS_5": "弱监督情绪（δ=0.5）", "CLS_daily": "弱监督情绪（当日）",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, h in zip(axes, [1, 5]):
        sub = df[df.h == h].set_index("factor").reindex(order).reset_index()
        sub["label"] = sub["factor"].map(label_map)
        y = np.arange(len(sub))[::-1]
        colors = []
        for f in sub["factor"]:
            if f.startswith("NAR"):
                colors.append(COLORS["blue"])
            elif f in ("LEGACY", "LEGACY_lag1", "PROTO_corr_ema31", "PROTO_corr_ema5"):
                colors.append(COLORS["gray"])
            else:
                colors.append(COLORS["orange"])
        ax.barh(y, sub["IC"], color=colors, alpha=0.88)
        for yi, v, t in zip(y, sub["IC"], sub["t_NW"]):
            ax.text(v + (0.0005 if v >= 0 else -0.0005), yi, f"{v:+.4f} (t={t:+.1f})",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["label"], fontsize=8.5)
        ax.set_title(f"（{'a' if h == 1 else 'b'}）{h} 日前向收益 RankIC")
        ax.set_xlabel("RankIC 均值")
        ax.set_xlim(-0.010, 0.046)
    axes[0].set_ylabel("因子")
    fig.suptitle("图 4  不同情绪/关注度因子的 RankIC 对比（活跃池，2023-01-01 ~ 2026-08-07）", y=1.01, fontsize=12)
    fig.tight_layout()
    _save(fig, "fig04_factor_comparison.png")


def fig05_nar_quintiles():
    df = pd.read_csv(TABLES_DIR / "nar_quintiles.csv")
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    x = np.arange(3)
    w = 0.16
    qcols = [f"Q{k}_pct" for k in range(1, 6)]
    palette = ["#c0504d", "#e6a04c", "#d9d15b", "#7fb069", "#2f6b4f"]
    for i, (qc, col) in enumerate(zip(qcols, palette)):
        vals = df.sort_values("h")[qc].to_numpy()
        bars = ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=f"Q{i+1}", alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.015), f"{v:+.3f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.4, rotation=90)
    hs = df.sort_values("h")
    for j, h in enumerate(hs["h"]):
        sp = hs.loc[hs.h == h, "Q5_minus_Q1_pct"].iloc[0]
        ax.text(j, 0.62, f"Q5−Q1 = {sp:+.3f}%", ha="center", fontsize=9, color="black")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(h)} 日前向收益" for h in hs["h"]])
    ax.set_ylabel("组合平均收益（%）")
    ax.set_ylim(-0.22, 0.71)
    ax.set_title("图 5  NAR 五分组平均收益（全样本 2022-01 ~ 2026-08，Q5 为低关注度组）")
    ax.legend(title="NAR 分组（低→高）", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.16), loc="upper center", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig05_nar_quintiles.png")


def fig06_cumulative_spreads():
    daily = pd.read_csv(TABLES_DIR / "portfolio_daily_timeseries.csv", parse_dates=["date"])
    blocks = pd.read_csv(TABLES_DIR / "portfolio_blocks_timeseries.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.4), sharex=True)
    for ax, df, date_col, cols, title, xlabel in [
        (axes[0], daily, "date", [("spread", "毛收益（0 bps）", COLORS["blue"]),
                                   ("spread_net10bps", "净收益（单边 10 bps）", COLORS["red"])],
         "（a）日频再平衡多空组合累计净值（Q5−Q1）", "日期"),
        (axes[1], blocks, "date", [("spread", "毛收益（0 bps）", COLORS["blue"]),
                                    ("spread_net10bps", "净收益（单边 10 bps）", COLORS["red"])],
         "（b）5 日分块再平衡多空组合累计净值（Q5−Q1）", "日期"),
    ]:
        for col, lab, c in cols:
            nav = (1 + df[col]).cumprod()
            ax.plot(df[date_col], nav, lw=1.6, color=c, label=lab)
            ax.annotate(f"{nav.iloc[-1]:.2f}", xy=(df[date_col].iloc[-1], nav.iloc[-1]),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=c)
        ax.axvspan(pd.Timestamp(HOLDOUT_START), df[date_col].max(), color=COLORS["gray"], alpha=0.08)
        ax.axhline(1.0, color="black", lw=0.6, ls=":")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("累计净值")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.text(pd.Timestamp(HOLDOUT_START) + pd.Timedelta(days=15), ax.get_ylim()[1] * 0.92, "留出期", color=COLORS["gray"], fontsize=8.5)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("图 6  NAR 多空组合累计净值与交易成本敏感性（活跃池，全样本）", fontsize=11.5)
    fig.tight_layout()
    _save(fig, "fig06_cumulative_spreads.png")


def fig07_decay_sensitivity():
    df = pd.read_csv(TABLES_DIR / "decay_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    colors = {"full": COLORS["blue"], "dev_2022_2024": COLORS["orange"], "holdout_2025_2026": COLORS["green"]}
    labels = {"full": "全样本", "dev_2022_2024": "开发期 2022-2024", "holdout_2025_2026": "留出期 2025-2026"}
    for ax, h in zip(axes, [1, 5, 10]):
        for win in ["full", "dev_2022_2024", "holdout_2025_2026"]:
            sub = df[(df.window == win) & (df.h == h)].sort_values("decay")
            ax.plot(sub["decay"], sub["IC"], marker="o", ms=4, lw=1.5, color=colors[win], label=labels[win])
        ax.axhline(0, color="black", lw=0.7)
        ax.set_title(f"{h} 日前向收益")
        ax.set_xlabel("EMA 衰减系数 δ")
        ax.set_xticks([0.3, 0.5, 0.7, 0.8, 0.9])
    axes[0].set_ylabel("RankIC 均值")
    axes[0].legend(frameon=False, fontsize=8.2, loc="lower right")
    fig.suptitle("图 7  NAR 对不同衰减系数 δ 与样本区间的敏感性（gain = 1−δ）", fontsize=11.5)
    fig.tight_layout()
    _save(fig, "fig07_decay_sensitivity.png")


def fig08_event_study():
    df = pd.read_csv(TABLES_DIR / "event_study.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), sharey=True)
    specs = [
        (axes[0], ["lex_pos", "lex_neg", "lex_neutral"], "（a）词典弱标签分组", ["词典正面", "词典负面", "词典中性"]),
        (axes[1], ["cls_pos", "cls_neg", "cls_neutral"], "（b）弱监督分类器分组（2023+）", ["分类器正面", "分类器负面", "分类器中性"]),
    ]
    cols = [COLORS["red"], COLORS["blue"], COLORS["gray"]]
    for ax, keys, title, labs in specs:
        for key, lab, c in zip(keys, labs, cols):
            sub = df[df.group == key].sort_values("k")
            ax.plot(sub["k"], sub["abn_mean_pct"], marker="o", ms=3.5, lw=1.5, color=c, label=lab)
        ax.axhline(0, color="black", lw=0.7)
        ax.axvline(0, color="black", lw=0.6, ls=":")
        ax.set_title(title)
        ax.set_xlabel("相对事件日 k（交易日）")
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.legend(frameon=False, fontsize=8.5)
    axes[0].set_ylabel("平均异常收益（%，相对全市场等权）")
    fig.suptitle("图 8  新闻事件窗口异常收益：情绪差异主要集中在事件日，随后整体回落（全样本）", fontsize=11.5)
    fig.tight_layout()
    _save(fig, "fig08_event_study.png")


def fig09_nar_yearly():
    df = pd.read_csv(TABLES_DIR / "nar_main_periods.csv")
    years = ["2022", "2023", "2024", "2025", "2026"]
    sub = df[df.window.isin(years)]
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = np.arange(len(years))
    w = 0.26
    for i, h in enumerate([1, 5, 10]):
        vals = [float(sub[(sub.window == y) & (sub.h == h)]["IC"].iloc[0]) for y in years]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=[COLORS["blue"], COLORS["orange"], COLORS["green"]][i],
                      alpha=0.88, label=f"{h} 日")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["2022", "2023", "2024", "2025", "2026\n(截至 8/7)"])
    ax.set_ylabel("RankIC 均值")
    ax.set_ylim(0, 0.058)
    ax.set_title("图 9  NAR 分年度 RankIC（2026 年样本仅 144 个交易日，IC 明显走弱）")
    ax.legend(title="预测期", frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig09_nar_yearly.png")


def fig10_robustness():
    df = pd.read_csv(TABLES_DIR / "robustness_tests.csv")
    sub = df[(df.window == "full") & (df.h == 1)].copy()
    label_map = {
        "baseline_active": "基准（活跃池）",
        "lag_1_trading_day": "因子滞后 1 个交易日",
        "NAR_binary": "二值关注度反转",
        "decay_0.5": "衰减系数 δ=0.5",
        "NAR_daily": "仅当日关注度",
        "all_price_universe": "全价格股票池",
        "exclude_top5pct_news_days": "剔除新闻量前 5% 交易日",
        "exclude_Apr_Aug_Oct": "剔除 4/8/10 月",
        "2023_2026_only": "仅 2023-2026",
    }
    sub["label"] = sub["test"].map(label_map).fillna(sub["test"])
    sub = sub.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    colors = [COLORS["blue"] if t == "baseline_active" else COLORS["gray"] for t in sub["test"]]
    ax.barh(y, sub["IC"], color=colors, alpha=0.88)
    for yi, v, t in zip(y, sub["IC"], sub["t_NW"]):
        ax.text(v + 0.0004, yi, f"{v:+.4f} (NW t={t:+.1f})", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("1 日前向收益 RankIC 均值")
    ax.set_xlim(-0.002, 0.030)
    ax.set_title("图 10  NAR 稳健性：1 日前向收益 RankIC（全样本）")
    fig.tight_layout()
    _save(fig, "fig10_robustness.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig01_data_overview()
    fig02_prototype_diagnostics()
    fig03_legacy_vs_corrected()
    fig04_factor_comparison()
    fig05_nar_quintiles()
    fig06_cumulative_spreads()
    fig07_decay_sensitivity()
    fig08_event_study()
    fig09_nar_yearly()
    fig10_robustness()
    print(f"全部图表已生成：{FIGURES_DIR}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
