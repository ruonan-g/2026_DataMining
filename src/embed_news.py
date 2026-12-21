"""可选步骤：重新生成 BGE 句向量缓存（仅当 data/cache 下缓存缺失或新闻更新后需要）。

说明：
- 仓库已附带与当前建模样本逐行对齐的 data/cache/news_embeddings.npy（使用 Git LFS）。
- 本脚本按与旧版一致的口径，只对新闻 content 编码；样本为“有 related_code 且时间在样本区间内”的新闻，
  不做去重（去重发生在 factor_model.py 读取阶段，以保证与缓存逐行对齐）。
- 原型字典向量仅在缺失时生成；如修改了旧版原型模板，可删除 dict_proto_embeddings.npy 后重跑。

依赖（可选）：sentence-transformers、torch。
运行：python src/embed_news.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, MODEL_NAME, NEWS_EMBED_CACHE, PROTO_EMBED_CACHE
from data_utils import read_processed_files, sample_before_dedup
from legacy_prototype import NEGATIVE_TEMPLATE_GROUPS, POSITIVE_TEMPLATE_GROUPS


def _get_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise SystemExit(
            "未安装 sentence-transformers，无法重新编码。"
            "仓库已附带新闻向量缓存，正常复现无需运行本脚本；"
            "如需重算，请先安装 sentence-transformers 与 torch。"
        ) from exc
    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed_news(force: bool = False) -> np.ndarray:
    if NEWS_EMBED_CACHE.exists() and not force:
        print(f"已存在新闻向量缓存，跳过：{NEWS_EMBED_CACHE}")
        return np.load(NEWS_EMBED_CACHE)

    pre = sample_before_dedup(read_processed_files())
    print(f"待编码新闻 {len(pre)} 条（有股票映射且在样本区间内）")
    model = _get_model()
    emb = model.encode(
        pre["content"].fillna("").astype(str).tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(NEWS_EMBED_CACHE, emb)
    print(f"新闻向量已保存：{NEWS_EMBED_CACHE}，shape={emb.shape}")
    return emb


def embed_prototypes(force: bool = False) -> np.ndarray:
    if PROTO_EMBED_CACHE.exists() and not force:
        print(f"已存在原型字典向量缓存，跳过：{PROTO_EMBED_CACHE}")
        return np.load(PROTO_EMBED_CACHE)

    model = _get_model()

    def _encode_groups(groups):
        protos = []
        for grp in groups:
            vecs = model.encode(
                grp,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            mean_v = vecs.mean(axis=0)
            protos.append(mean_v / (np.linalg.norm(mean_v) + 1e-8))
        return np.vstack(protos).astype(np.float32)

    dict_emb = np.vstack([_encode_groups(POSITIVE_TEMPLATE_GROUPS), _encode_groups(NEGATIVE_TEMPLATE_GROUPS)])
    np.save(PROTO_EMBED_CACHE, dict_emb)
    print(f"原型字典向量已保存：{PROTO_EMBED_CACHE}，shape={dict_emb.shape}")
    return dict_emb


def main(force: bool = False):
    embed_news(force=force)
    embed_prototypes(force=False)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(force="--force" in sys.argv)
