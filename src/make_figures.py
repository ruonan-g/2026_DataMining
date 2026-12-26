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
from matplotlib.patches import Patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FIGURE_FONT, FIGURES_DIR, HOLDOUT_START, TABLES_DIR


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

CORE_ORDER = [
    "NAR_8", "NAR_binary", "NAR_5", "NAR_daily",
    "LEX_8", "LEX_5", "LEX_daily",
    "CLS_8", "CLS_5", "CLS_daily",
]
GROUP_COLORS = {
    "attention": COLORS["blue"],
    "sentiment_lexicon": COLORS["orange"],
    "sentiment_cls": COLORS["green"],
}
GROUP_NAMES = {
    "attention": "关注度因子",
    "sentiment_lexicon": "词典情绪因子",
    "sentiment_cls": "弱监督情绪因子",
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
    ax.plot(df["date"], df["n_news_model"].rolling(20, min_periods=5).mean(), color=COLORS["orange"], lw=1.6,
            label="20 日移动平均")
    spike_idx = int(df["n_news_model"].idxmax())
    spike = df.loc[spike_idx]
    ax.annotate(f"峰值 {spike.date.date()}: {int(spike.n_news_model)} 条", xy=(spike.date, spike.n_news_model),
                xytext=(spike.date - pd.Timedelta(days=430), 850),
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=0.8), fontsize=9)
    ax.set_ylabel("新闻条数")
    ax.set_title("图 1  数据概览：映射到价格池的每日新闻数与活跃股票数（2022-01-04 ~ 2026-08-07）")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax.axvspan(pd.Timestamp(HOLDOUT_START), df["date"].max(), color=COLORS["gray"], alpha=0.08)
    ax.text(pd.Timestamp(HOLDOUT_START) + pd.Timedelta(days=20), ax.get_ylim()[1] * 0.80, "复核窗口", color=COLORS["gray"],
            fontsize=9)

    ax2 = axes[1]
    ax2.plot(df["date"], df["n_active_codes"], color=COLORS["green"], lw=1.2,
             label="活跃股票数（过去 5 个交易日内有映射新闻）")
    ax2.fill_between(df["date"], 0, df["n_active_codes"], color=COLORS["green"], alpha=0.12)
    ax2.axvspan(pd.Timestamp(HOLDOUT_START), df["date"].max(), color=COLORS["gray"], alpha=0.08)
    ax2.set_ylabel("股票数")
    ax2.set_xlabel("日期")
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    _save(fig, "fig01_data_overview.png")


def fig02_factor_ic_comparison():
    df = pd.read_csv(TABLES_DIR / "factor_scorecard_2023_2026.csv")
    core = df[df["role"] == "core"].copy()
    core["__ord"] = core["factor"].map({f: i for i, f in enumerate(CORE_ORDER)})
    core = core.sort_values("__ord")
    y = np.arange(len(core))[::-1]
    colors = [GROUP_COLORS.get(g, COLORS["gray"]) for g in core["group"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    specs = [
        (axes[0], "IC_h1", "IC_h5", "（a）RankIC 均值（1 日 / 5 日）", "RankIC", 3),
        (axes[1], "ICIR_h1", "ICIR_h5", "（b）ICIR（1 日 / 5 日，未年化）", "ICIR = mean(IC) / std(IC)", 3),
    ]
    for ax, c1, c5, title, xlabel, nd in specs:
        b1 = ax.barh(y + 0.18, core[c1], height=0.34, color=colors, alpha=0.92, edgecolor="none")
        b5 = ax.barh(y - 0.18, core[c5], height=0.34, color=colors, alpha=0.42, hatch="///", edgecolor="white")
        for yi, v, v5 in zip(y, core[c1], core[c5]):
            ax.text(v + (0.0004 if v >= 0 else -0.0004), yi + 0.18, f"{v:+.3f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7.8)
            ax.text(v5 + (0.0004 if v5 >= 0 else -0.0004), yi - 0.18, f"{v5:+.3f}", va="center",
                    ha="left" if v5 >= 0 else "right", fontsize=7.2, color="#555555")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        lo = min(core[c1].min(), core[c5].min(), 0.0)
        hi = max(core[c1].max(), core[c5].max(), 0.0)
        pad = (hi - lo) * 0.18 if hi > lo else 0.01
        ax.set_xlim(lo - pad, hi + pad)
    t_labels = [f"{lab}  (NW t={t:+.1f})" for lab, t in zip(core["label"], core["t_NW_h1"])]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(t_labels, fontsize=8.6)
    handles = [Patch(facecolor=GROUP_COLORS[g], label=GROUP_NAMES[g]) for g in ["attention", "sentiment_lexicon", "sentiment_cls"]]
    handles += [Patch(facecolor="#9aa0a6", alpha=0.92, label="1 日开盘到开盘收益"), Patch(facecolor="#9aa0a6", alpha=0.42, hatch="///", label="5 日开盘到开盘收益")]
    axes[1].legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=8.2)
    fig.suptitle("图 2  情绪因子与关注度因子的横截面预测力比较（活跃池，2023-01-01 ~ 2026-08-07，871 个交易日）",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    _save(fig, "fig02_factor_ic_comparison.png")


def fig03_factor_portfolio_scorecard():
    df = pd.read_csv(TABLES_DIR / "factor_scorecard_2023_2026.csv")
    core = df[df["role"] == "core"].copy()
    core["__ord"] = core["factor"].map({f: i for i, f in enumerate(CORE_ORDER)})
    core = core.sort_values("__ord")
    y = np.arange(len(core))[::-1]
    colors = [GROUP_COLORS.get(g, COLORS["gray"]) for g in core["group"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    specs = [
        (axes[0], "daily_net_excess_long", "block5_net_excess_long",
         "（a）净年化超额收益率（多头相对活跃池，%）", "年化超额收益率（%）", 100.0, 2),
        (axes[1], "daily_net_sharpe_long_excess", "block5_net_sharpe_long_excess",
         "（b）净 Sharpe（多头超额）", "Sharpe（年化，无风险利率按 0）", 1.0, 2),
    ]
    for ax, cd, cb, title, xlabel, scale, nd in specs:
        vd = core[cd].to_numpy() * scale
        vb = core[cb].to_numpy() * scale
        ax.barh(y + 0.18, vd, height=0.34, color=colors, alpha=0.38, edgecolor="none")
        ax.barh(y - 0.18, vb, height=0.34, color=colors, alpha=0.92, edgecolor="none")
        for yi, a, b in zip(y, vd, vb):
            ax.text(a + (0.25 if a >= 0 else -0.25), yi + 0.18, f"{a:+.1f}", va="center",
                    ha="left" if a >= 0 else "right", fontsize=7.4, color="#555555")
            ax.text(b + (0.25 if b >= 0 else -0.25), yi - 0.18, f"{b:+.1f}", va="center",
                    ha="left" if b >= 0 else "right", fontsize=7.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        lo = min(vd.min(), vb.min(), 0.0)
        hi = max(vd.max(), vb.max(), 0.0)
        pad = max((hi - lo) * 0.18, 0.5)
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(core["label"], fontsize=8.6)
    handles = [Patch(facecolor=GROUP_COLORS[g], label=GROUP_NAMES[g]) for g in ["attention", "sentiment_lexicon", "sentiment_cls"]]
    handles += [Patch(facecolor="#9aa0a6", alpha=0.38, label="日频调仓（净）"), Patch(facecolor="#9aa0a6", alpha=0.92, label="5 日分块调仓（净）")]
    axes[1].legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor="none", fontsize=8.2)
    fig.suptitle("图 3  统一费率下各核心因子的组合表现：净年化超额收益率与净 Sharpe（2023-2026）", y=1.02, fontsize=12)
    fig.tight_layout()
    _save(fig, "fig03_factor_portfolio_scorecard.png")


def fig04_fama_macbeth():
    df = pd.read_csv(TABLES_DIR / "fama_macbeth.csv")
    sub = df[df["h"] == 1].copy()

    def get(spec, var):
        r = sub[(sub["spec"] == spec) & (sub["variable"] == var)]
        if r.empty:
            return None
        row = r.iloc[0]
        coef, t = float(row["coef"]), float(row["t_NW"])
        se = abs(coef / t) if abs(t) > 1e-12 else np.nan
        return coef, 1.96 * se, t

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    ax = axes[0]
    specs = [
        ("S2_NAR+controls", "NAR+价格控制"),
        ("S4_NAR+tone", "NAR+情绪（无价格控制）"),
        ("S5_NAR+tone+controls", "NAR+情绪+价格控制"),
        ("S6_NAR+CLS+controls", "NAR+CLS+价格控制"),
        ("S7_NAR+LEX+controls", "NAR+LEX+价格控制"),
    ]
    y = np.arange(len(specs))[::-1]
    for yi, (spec, lab) in zip(y, specs):
        res = get(spec, "NAR_8")
        if res is None:
            continue
        coef, ci, t = res
        ax.errorbar(coef, yi, xerr=ci, fmt="o", color=COLORS["blue"], ecolor=COLORS["blue"], capsize=3, ms=5)
        ax.text(coef + ci + 0.001, yi, f"{coef:+.4f} (t={t:+.1f})", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in specs], fontsize=8.8)
    ax.set_xlabel("横截面回归系数（95% 置信区间，NW t）")
    ax.set_title("（a）NAR_8 在不同规格中的系数")
    ax.set_xlim(-0.004, 0.058)

    ax2 = axes[1]
    specs2 = [
        ("S3_tone_only", "S3 仅情绪"),
        ("S4_NAR+tone", "S4 NAR+情绪"),
        ("S5_NAR+tone+controls", "S5 NAR+情绪+价格"),
        ("S6_NAR+CLS+controls", "S6 NAR+CLS+价格"),
        ("S7_NAR+LEX+controls", "S7 NAR+LEX+价格"),
    ]
    y2 = np.arange(len(specs2))[::-1]
    for var, col, marker, offset in [("CLS_5", COLORS["orange"], "o", 0.12), ("LEX_8", COLORS["green"], "s", -0.12)]:
        for yi, (spec, lab) in zip(y2, specs2):
            res = get(spec, var)
            if res is None:
                continue
            coef, ci, t = res
            ax2.errorbar(coef, yi + offset, xerr=ci, fmt=marker, color=col, ecolor=col, capsize=3, ms=5,
                         label=var if (spec == "S3_tone_only") else None)
            if spec in ("S4_NAR+tone", "S5_NAR+tone+controls"):
                ax2.text(coef + (ci if coef >= 0 else -ci) + (0.001 if coef >= 0 else -0.001), yi + offset,
                         f"{coef:+.4f} (t={t:+.1f})", va="center", ha="left" if coef >= 0 else "right", fontsize=7.6)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lab for _, lab in specs2], fontsize=8.8)
    ax2.set_xlabel("横截面回归系数（95% 置信区间）")
    ax2.set_title("（b）情绪因子与 NAR 同列时的系数")
    ax2.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax2.set_xlim(-0.014, 0.024)
    fig.suptitle("图 4  Fama–MacBeth 横截面回归（2023-2026，871 日，h=1）：控制价格特征与相互竞争后，仅 NAR_8 保持显著",
                 y=1.02, fontsize=11.5)
    fig.tight_layout()
    _save(fig, "fig04_fama_macbeth.png")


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
    ax.set_xticklabels([f"{int(h)} 日开盘→开盘" for h in hs["h"]])
    ax.set_ylabel("组合平均收益（%）")
    ax.set_ylim(-0.22, 0.71)
    ax.set_title("图 5  NAR_8 五分组平均收益（全样本 2022-01 ~ 2026-08，Q5 为低关注度组）")
    ax.legend(title="NAR 分组（低→高）", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.16), loc="upper center", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig05_nar_quintiles.png")


def fig06_cumulative_spreads():
    daily = pd.read_csv(TABLES_DIR / "portfolio_daily_timeseries.csv", parse_dates=["date"])
    blocks = pd.read_csv(TABLES_DIR / "portfolio_blocks_timeseries.csv", parse_dates=["date"])
    daily = daily[(daily["factor"] == "NAR_8") & (daily["window"] == "full_2022_2026")].sort_values("date")
    blocks = blocks[(blocks["factor"] == "NAR_8") & (blocks["window"] == "full_2022_2026")].sort_values("date")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), sharex="col")
    panels = [
        (axes[0, 0], daily, "spread", "spread_net", "（a）日频：多空价差（Q5−Q1）"),
        (axes[0, 1], daily, "long_excess", "long_excess_net", "（b）日频：多头相对活跃池超额"),
        (axes[1, 0], blocks, "spread", "spread_net", "（c）5 日分块：多空价差（Q5−Q1）"),
        (axes[1, 1], blocks, "long_excess", "long_excess_net", "（d）5 日分块：多头相对活跃池超额"),
    ]
    for ax, df, gcol, ncol, title in panels:
        nav_g = (1.0 + df[gcol]).cumprod()
        nav_n = (1.0 + df[ncol]).cumprod()
        ax.plot(df["date"], nav_g, lw=1.6, color=COLORS["blue"], label="毛收益")
        ax.plot(df["date"], nav_n, lw=1.6, color=COLORS["red"], label="净收益（统一费率）")
        ax.annotate(f"{nav_g.iloc[-1]:.2f}", xy=(df["date"].iloc[-1], nav_g.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=COLORS["blue"])
        ax.annotate(f"{nav_n.iloc[-1]:.2f}", xy=(df["date"].iloc[-1], nav_n.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=COLORS["red"])
        ax.axvspan(pd.Timestamp(HOLDOUT_START), df["date"].max(), color=COLORS["gray"], alpha=0.08)
        ax.axhline(1.0, color="black", lw=0.6, ls=":")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("累计净值")
        ax.legend(frameon=False, fontsize=8.4, loc="upper left")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        if ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlabel("日期")
    fig.suptitle("图 6  NAR_8 多空与多头超额累计净值：统一费率下净收益转负（活跃池，全样本）",
                 y=1.01, fontsize=11.5)
    fig.tight_layout()
    _save(fig, "fig06_cumulative_spreads.png")


def fig07_decay_sensitivity():
    df = pd.read_csv(TABLES_DIR / "decay_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    colors = {"full": COLORS["blue"], "dev_2022_2024": COLORS["orange"], "holdout_2025_2026": COLORS["green"]}
    labels = {"full": "全样本", "dev_2022_2024": "开发期 2022-2024", "holdout_2025_2026": "复核期 2025-2026"}
    for ax, h in zip(axes, [1, 5, 10]):
        for win in ["full", "dev_2022_2024", "holdout_2025_2026"]:
            sub = df[(df.window == win) & (df.h == h)].sort_values("decay")
            ax.plot(sub["decay"], sub["IC"], marker="o", ms=4, lw=1.5, color=colors[win], label=labels[win])
        ax.axhline(0, color="black", lw=0.7)
        ax.set_title(f"{h} 日开盘到开盘")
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
    fig.suptitle("图 8  新闻事件窗口异常收益：负面情绪事件日明显跑输，之后各组差异收窄（全样本）", fontsize=11.5)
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
    ax.set_title("图 9  NAR_8 分年度 RankIC（2026 年样本仅 144 个交易日，h=5/10 明显回落）")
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
    ax.set_xlabel("1 日开盘到开盘收益 RankIC 均值")
    ax.set_xlim(-0.002, 0.030)
    ax.set_title("图 10  NAR_8 稳健性：1 日开盘到开盘收益 RankIC（全样本）")
    fig.tight_layout()
    _save(fig, "fig10_robustness.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig01_data_overview()
    fig02_factor_ic_comparison()
    fig03_factor_portfolio_scorecard()
    fig04_fama_macbeth()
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
