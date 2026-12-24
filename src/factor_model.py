"""情绪打分与因子构造（正式流程）。

流程：
1. 读取建模样本与仓库已有的 BGE 句向量缓存，按标题-时间-代码去重（保留首条并同步剔除向量）；
2. 复算旧版 25 组原型得分，仅用于诊断（原型相似度、得分分布、与词典弱标签对比）；
3. 用透明金融词典生成弱标签（高置信度、低覆盖），以 BGE 句向量为特征做逐年 walk-forward
   逻辑回归，得到 2023-2026 的样本外情绪分数；并用样本外年份的弱标签一致率检验；
4. 把新闻时点按统一 T+1 规则映射到交易日（无论当天何时发布，均计入严格晚于发布自然日的下一个交易日），按
   (股票, 交易日) 聚合，构造以下日频因子矩阵：
   - NAR_8 = -EMA_{0.8}(log(1 + 新闻条数))：叙事关注度（近期新闻热度）的负向，即“关注度反转”；
   - NAR_binary = -EMA_{0.8}(1[有条新闻])；NAR_5 / NAR_daily 用于敏感性；
   - LEX_8 = EMA_{0.8}(词典净分之和)；LEX_5 / LEX_daily；
   - CLS_5 / CLS_8 / CLS_daily：弱监督分类器得分之和的 EMA（2023 年起有值）；
   - PROTO_corr_ema31 / PROTO_corr_ema5：修正时点后的旧原型因子；
   - LEGACY：旧版直接落盘的因子（自然日 EMA，未修正时点），仅作对照；
5. 保存因子面板、新闻级得分和诊断表。

运行：python src/factor_model.py （或 python src/calculate_factor.py）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    ACTIVE_LOOKBACK,
    CLS_DECAY_LONG,
    CLS_DECAY_SHORT,
    FACTOR_V2_DIR,
    LEGACY_FACTOR_DIR,
    LEX_DECAY,
    LOGIT_C,
    LOGIT_MAX_ITER,
    NAR_DECAY,
    NAR_GAIN,
    OOS_START_YEAR,
    PROTO_EMBED_CACHE,
    TABLES_DIR,
    WEAK_LABEL_THRESHOLD,
)
from data_utils import (
    build_matrix,
    ema,
    load_news_with_embeddings,
    load_prices,
    map_trade_date,
    sample_before_dedup,
    signal_calendar,
)
from legacy_prototype import (
    NEGATIVE_TEMPLATE_GROUPS,
    POSITIVE_TEMPLATE_GROUPS,
    compute_total_interpretation,
)
from sentiment import clean_text_for_sentiment, score_lexicon, weak_labels


def compute_prototype_diagnostics(news: pd.DataFrame, emb: np.ndarray, dict_emb: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """复算旧原型得分并输出诊断表。"""
    n_pos = len(POSITIVE_TEMPLATE_GROUPS)
    assert n_pos == len(NEGATIVE_TEMPLATE_GROUPS) == 25
    pos_proto = dict_emb[:n_pos]
    neg_proto = dict_emb[n_pos:]

    cos_mat = pos_proto @ neg_proto.T
    diag = np.diag(cos_mat)
    worst_pair = int(np.argmax(diag))
    pair_df = pd.DataFrame(
        {
            "pair_index": np.arange(1, n_pos + 1),
            "pos_neg_cosine": diag,
            "max_abs_cosine_with_other_neg": np.max(np.abs(cos_mat), axis=1),
        }
    )

    n = emb.shape[0]
    proto_score = np.empty(n, dtype=np.float32)
    chunk = 20000
    for s in range(0, n, chunk):
        e = np.asarray(emb[s : s + chunk], dtype=np.float32)
        proto_score[s : s + chunk] = compute_total_interpretation(e, dict_emb)

    news = news.copy()
    news["proto"] = proto_score
    weak = news["weak_label"].to_numpy()
    pos_m = weak == 1
    neg_m = weak == -1

    rows = [
        ("n_template_pairs", n_pos, "旧版正负原型组数（每组 3 句）"),
        ("pos_neg_cosine_mean", float(diag.mean()), "25 组正负原型质心余弦均值"),
        ("pos_neg_cosine_median", float(np.median(diag)), "中位数"),
        ("pos_neg_cosine_min", float(diag.min()), "最小值"),
        ("pos_neg_cosine_max", float(diag.max()), f"最大值（第 {worst_pair + 1} 组，业绩类）"),
        ("pos_neg_cosine_pairs_gt_0_8", int((diag > 0.8).sum()), "余弦超过 0.8 的原型组数"),
        ("n_news_scored", int(n), "计算旧原型得分的去重新闻数"),
        ("proto_score_mean", float(proto_score.mean()), "旧原型得分均值"),
        ("proto_score_median", float(np.median(proto_score)), "旧原型得分中位数"),
        ("proto_score_std", float(proto_score.std(ddof=1)), "旧原型得分标准差"),
        ("proto_score_q05", float(np.quantile(proto_score, 0.05)), "5% 分位数"),
        ("proto_score_q95", float(np.quantile(proto_score, 0.95)), "95% 分位数"),
        ("proto_score_positive_share", float((proto_score > 0).mean()), "旧原型得分为正的比例"),
        ("lex_weak_pos_n", int(pos_m.sum()), "词典弱标签为正的新闻数"),
        ("lex_weak_neg_n", int(neg_m.sum()), "词典弱标签为负的新闻数"),
        ("proto_mean_on_lex_pos", float(proto_score[pos_m].mean()), "词典弱标签为正组的旧原型得分均值"),
        ("proto_mean_on_lex_neg", float(proto_score[neg_m].mean()), "词典弱标签为负组的旧原型得分均值"),
        ("proto_positive_share_on_lex_neg", float((proto_score[neg_m] > 0).mean()), "词典弱标签为负但旧原型得分为正的占比"),
        ("proto_positive_share_on_lex_pos", float((proto_score[pos_m] > 0).mean()), "词典弱标签为正且旧原型得分为正的占比"),
        ("corr_proto_lexnet_pearson", float(np.corrcoef(proto_score, news["lex_net"].to_numpy())[0, 1]), "旧原型得分与词典净分 Pearson 相关"),
    ]
    diag_df = pd.DataFrame(rows, columns=["metric", "value", "note"])
    return diag_df, pair_df, news


def walk_forward_sentiment_scores(
    news: pd.DataFrame, emb: np.ndarray, weak: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """逐年 walk-forward 训练弱监督逻辑回归，并输出样本外弱标签一致率。"""
    years = news["dt"].dt.year.to_numpy()
    cls_score = np.full(len(news), np.nan, dtype=np.float32)
    val_rows = []

    # 逐年 walk-forward：用于生成 2023-2026 的样本外得分
    for test_year in range(OOS_START_YEAR, int(years.max()) + 1):
        tr = (years < test_year) & (weak != 0)
        te_idx = np.where(years == test_year)[0]
        t0 = time.time()
        clf = LogisticRegression(C=LOGIT_C, solver="liblinear", max_iter=LOGIT_MAX_ITER)
        clf.fit(np.asarray(emb[tr], dtype=np.float32), weak[tr])
        for s in range(0, len(te_idx), 20000):
            ii = te_idx[s : s + 20000]
            cls_score[ii] = clf.decision_function(np.asarray(emb[ii], dtype=np.float32)).astype(np.float32)
        m = weak[te_idx] != 0
        y_true = weak[te_idx][m]
        pred = np.where(cls_score[te_idx][m] > 0, 1, -1)
        val_rows.append(
            {
                "model": f"walk_forward_{test_year}",
                "train_period": f"<{test_year}",
                "test_period": str(test_year),
                "n_train": int(tr.sum()),
                "n_test_labeled": int(m.sum()),
                "n_scored": int(len(te_idx)),
                "accuracy": float(accuracy_score(y_true, pred)),
                "macro_f1": float(f1_score(y_true, pred, average="macro")),
                "majority_baseline": float(max((y_true == 1).mean(), (y_true == -1).mean())),
            }
        )
        print(f"  walk-forward {test_year}: train={int(tr.sum())}, scored={len(te_idx)}, "
              f"weak-label acc={val_rows[-1]['accuracy']:.4f}, macroF1={val_rows[-1]['macro_f1']:.4f} "
              f"({time.time() - t0:.1f}s)")

    # 固定留出检验：用 2024 年及以前样本训练，在 2025-2026 弱标签上评估
    tr = (years <= 2024) & (weak != 0)
    te = (years >= 2025) & (weak != 0)
    clf = LogisticRegression(C=LOGIT_C, solver="liblinear", max_iter=LOGIT_MAX_ITER)
    clf.fit(np.asarray(emb[tr], dtype=np.float32), weak[tr])
    pred = clf.predict(np.asarray(emb[te], dtype=np.float32))
    val_rows.append(
        {
            "model": "fixed_holdout",
            "train_period": "<=2024",
            "test_period": "2025-2026",
            "n_train": int(tr.sum()),
            "n_test_labeled": int(te.sum()),
            "n_scored": int(((years >= 2025)).sum()),
            "accuracy": float(accuracy_score(weak[te], pred)),
            "macro_f1": float(f1_score(weak[te], pred, average="macro")),
            "majority_baseline": float(max((weak[te] == 1).mean(), (weak[te] == -1).mean())),
        }
    )
    # 对 2023-2026 全部新闻，另训练一个截至 2024 的固定模型用做 2025-2026 的稳健性？
    # 主面板仍采用逐年 walk-forward 得分，保证每年得分只使用此前年份的弱标签。
    val_df = pd.DataFrame(val_rows)

    wl_rows = []
    for y in sorted(np.unique(years)):
        m = years == y
        wl_rows.append(
            {
                "year": int(y),
                "n_news": int(m.sum()),
                "weak_pos": int((weak[m] == 1).sum()),
                "weak_neg": int((weak[m] == -1).sum()),
                "weak_abstain": int((weak[m] == 0).sum()),
                "weak_label_coverage": float((weak[m] != 0).mean()),
                "pos_share_among_labeled": float((weak[m] == 1).sum() / max((weak[m] != 0).sum(), 1)),
            }
        )
    wl_df = pd.DataFrame(wl_rows)
    return cls_score, val_df, wl_df


def _load_legacy_factor(codes: list[str], calendar: pd.DatetimeIndex) -> np.ndarray:
    """读取旧版 data/factor/*.csv 并按信号交易日、价格股票池重排。"""
    if not Path(LEGACY_FACTOR_DIR).exists():
        raise FileNotFoundError(f"旧版因子目录不存在：{LEGACY_FACTOR_DIR}")
    parts = []
    missing = []
    for day in calendar:
        f = Path(LEGACY_FACTOR_DIR) / f"{day:%Y-%m-%d}.csv"
        if not f.exists():
            missing.append(str(day.date()))
            parts.append(np.full(len(codes), np.nan))
            continue
        d = pd.read_csv(f, dtype={"Stkcd": str}, usecols=["Stkcd", "factor_value"])
        s = d.drop_duplicates("Stkcd").set_index("Stkcd")["factor_value"].reindex(codes).fillna(0.0)
        parts.append(s.to_numpy(dtype=np.float64))
    if missing:
        print(f"警告：旧版因子缺少 {len(missing)} 个交易日，例如 {missing[:3]}")
    mat = np.column_stack(parts).astype(np.float64)
    return mat


def build_factor_panel() -> dict:
    t0 = time.time()
    FACTOR_V2_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    calendar = signal_calendar(prices)
    codes = prices.columns.tolist()
    code_set = set(codes)

    news, emb, audit = load_news_with_embeddings()
    print(f"样本：去重前 {audit['sample_rows_before_dedup']} 条，去除重复 {audit['duplicate_rows_removed']} 条，"
          f"去重后 {audit['sample_rows_after_dedup']} 条；句向量 {emb.shape}")

    # 词典打分与弱标签
    texts = clean_text_for_sentiment(news["title"], news["content"])
    lex = score_lexicon(texts)
    news["lex_net"] = lex.net_score.astype(np.float32)
    news["weak_label"] = weak_labels(lex, threshold=WEAK_LABEL_THRESHOLD).astype(np.int8)
    print(f"词典打分完成：非零净分占比 {(lex.net_score != 0).mean():.3f}，"
          f"弱标签 +1={int((news['weak_label'] == 1).sum())}, -1={int((news['weak_label'] == -1).sum())}, "
          f"弃权={int((news['weak_label'] == 0).sum())}")

    # 旧原型诊断（在词典弱标签列生成之后，便于对比）
    dict_emb = np.load(PROTO_EMBED_CACHE)
    proto_diag_df, proto_pairs_df, news = compute_prototype_diagnostics(news, emb, dict_emb)
    proto_diag_df.to_csv(TABLES_DIR / "prototype_diagnostics.csv", index=False, encoding="utf-8-sig")
    proto_pairs_df.to_csv(TABLES_DIR / "prototype_pair_cosines.csv", index=False, encoding="utf-8-sig")
    print("旧原型诊断完成：25 组正负原型余弦均值 = {:.3f}，最大 = {:.3f}（第 {} 组）".format(
        float(proto_diag_df.loc[proto_diag_df.metric == "pos_neg_cosine_mean", "value"].iloc[0]),
        float(proto_diag_df.loc[proto_diag_df.metric == "pos_neg_cosine_max", "value"].iloc[0]),
        int(proto_pairs_df.loc[proto_pairs_df.pos_neg_cosine.idxmax(), "pair_index"]),
    ))

    # 弱监督情绪模型
    print("训练弱监督情绪分类器（逐年 walk-forward，逻辑回归 C=%.1f）..." % LOGIT_C)
    cls_score, val_df, wl_df = walk_forward_sentiment_scores(news, emb, news["weak_label"].to_numpy())
    news["cls_score"] = cls_score
    val_df.to_csv(TABLES_DIR / "sentiment_model_validation.csv", index=False, encoding="utf-8-sig")
    wl_df.to_csv(TABLES_DIR / "weak_label_counts.csv", index=False, encoding="utf-8-sig")
    fixed = val_df[val_df.model == "fixed_holdout"].iloc[0]
    print(f"固定留出检验（<=2024 训练，2025-2026 评估）：acc={fixed.accuracy:.4f}, macroF1={fixed.macro_f1:.4f}, "
          f"majority={fixed.majority_baseline:.4f}, n={int(fixed.n_test_labeled)}")

    # 交易时点映射
    news["trade_date"] = pd.to_datetime(map_trade_date(news["dt"], prices.index))
    in_price = news["related_code"].isin(code_set)
    in_cal = news["trade_date"].notna() & news["trade_date"].isin(calendar)
    model_df = news.loc[in_price & in_cal].copy()
    model_df["__one__"] = 1.0
    print(f"映射到交易日：价格池内且落在信号区间的新闻 {len(model_df)} 条（剔除区间外 {int((in_price & ~in_cal).sum())} 条）")

    # 因子矩阵
    cnt = build_matrix(model_df, codes, calendar, "__one__", "sum")
    active = pd.DataFrame(cnt.T).rolling(ACTIVE_LOOKBACK, min_periods=1).sum().T.to_numpy() > 0
    logc = np.log1p(cnt)

    att8 = ema(logc, NAR_DECAY, NAR_GAIN)
    factors: dict[str, np.ndarray] = {
        "NAR_8": -att8,
        "ATT_8": att8,
        "NAR_binary": -ema((cnt > 0).astype(float), NAR_DECAY, NAR_GAIN),
        "NAR_5": -ema(logc, 0.5, 0.5),
        "NAR_daily": -logc,
        "LEX_daily": build_matrix(model_df, codes, calendar, "lex_net", "sum"),
        "LEX_5": ema(build_matrix(model_df, codes, calendar, "lex_net", "sum"), 0.5, 0.5),
        "LEX_8": ema(build_matrix(model_df, codes, calendar, "lex_net", "sum"), LEX_DECAY, 1 - LEX_DECAY),
        "CLS_daily": build_matrix(model_df, codes, calendar, "cls_score", "sum"),
        "CLS_5": ema(build_matrix(model_df, codes, calendar, "cls_score", "sum"), CLS_DECAY_SHORT, 1 - CLS_DECAY_SHORT),
        "CLS_8": ema(build_matrix(model_df, codes, calendar, "cls_score", "sum"), CLS_DECAY_LONG, 1 - CLS_DECAY_LONG),
        "PROTO_corr_daily": build_matrix(model_df, codes, calendar, "proto", "sum"),
        "PROTO_corr_ema31": ema(build_matrix(model_df, codes, calendar, "proto", "sum"), 0.31, 0.9),
        "PROTO_corr_ema5": ema(build_matrix(model_df, codes, calendar, "proto", "sum"), 0.5, 0.5),
    }
    factors["PROTO_corr_ema5"] = ema(factors["PROTO_corr_daily"], 0.5, 0.5)
    factors["LEGACY"] = _load_legacy_factor(codes, calendar)

    np.savez_compressed(
        FACTOR_V2_DIR / "factor_panel.npz",
        codes=np.array(codes, dtype="U6"),
        calendar=calendar.to_numpy(dtype="datetime64[ns]"),
        cnt=cnt.astype(np.float32),
        active=active.astype(np.uint8),
        **{k: v.astype(np.float32) for k, v in factors.items()},
    )
    save_cols = ["time", "related_code", "trade_date", "lex_net", "proto", "cls_score", "weak_label"]
    news[save_cols].to_pickle(FACTOR_V2_DIR / "news_scores.pkl")

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample": audit,
        "n_news_model": int(len(model_df)),
        "n_news_price_pool_outside_signal": int((in_price & ~in_cal).sum()),
        "n_codes": len(codes),
        "n_signal_days": len(calendar),
        "signal_start": str(calendar.min().date()),
        "signal_end": str(calendar.max().date()),
        "factor_names": sorted(factors.keys()),
        "weak_label_threshold": WEAK_LABEL_THRESHOLD,
        "logit_C": LOGIT_C,
        "nar_decay": NAR_DECAY,
        "nar_gain": NAR_GAIN,
        "active_lookback_days": ACTIVE_LOOKBACK,
        "active_mean": float(active.sum(axis=0).mean()),
        "prototype": {r.metric: r.value for r in proto_diag_df.itertuples(index=False)},
        "sentiment_holdout": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)) for k, v in fixed.to_dict().items()},
    }
    with open(FACTOR_V2_DIR / "factor_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(f"因子面板已保存：{FACTOR_V2_DIR / 'factor_panel.npz'}")
    print("  " + ", ".join(sorted(factors.keys())))
    print(f"因子构造耗时 {time.time() - t0:.1f}s")
    return {"factors": factors, "codes": codes, "calendar": calendar, "cnt": cnt, "active": active, "news": news}


def main():
    build_factor_panel()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
