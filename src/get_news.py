"""按日抓取财联社公司电报新闻（数据获取步骤，通常无需重跑，仓库已附原始/处理后数据）。

接口：levistock.news_telegraph_cls(date=..., category="company")，无需 API Key。
输出：data/rawdata/{year}财联社历史新闻.csv。

修正：
- 输出路径改为基于项目根目录的绝对路径，避免从非项目根目录运行时写到错误位置；
- 对单日请求加入重试，失败日期单独记录；
- 原函数名 `get_anouncements` 保留兼容，同时提供拼写正确的 `get_announcements` 别名。
依赖：levistock（仅抓取新闻时需要，不在核心复现依赖内）。
运行：python src/get_news.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "rawdata"


def get_anouncements(start_year: int, end_year: int, retries: int = 3):
    try:
        import levistock as lk
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise SystemExit("未安装 levistock，无法抓取新闻。仓库已附带抓取结果，可直接从 readnprocess_data.py 开始复现。") from exc

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(start_year, end_year + 1):
        date_list = pd.date_range(start=f"{year}-01-01", end=f"{year}-12-31", freq="D")
        df_list = []
        failed_dates = []

        for dt in date_list:
            date_str = dt.strftime("%Y-%m-%d")
            data = None
            last_err = None
            for attempt in range(retries):
                try:
                    data = lk.news_telegraph_cls(date=date_str, category="company")
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    time.sleep(0.5 * (attempt + 1))
            if data is None:
                failed_dates.append(date_str)
                print(f"{date_str} 获取失败（重试 {retries} 次）：{last_err}")
                continue
            df = pd.DataFrame(data)
            df_list.append(df)
            print(f"{date_str} 的新闻获取成功，共 {len(df)} 条新闻")

        print(f"{year} 年获取失败的日期：{failed_dates}")
        if df_list:
            df_all = pd.concat(df_list, ignore_index=True)
            out_path = RAW_DATA_DIR / f"{year}财联社历史新闻.csv"
            df_all.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"已保存：{out_path}，共 {len(df_all)} 条")
        else:
            print(f"{year} 年没有任何成功日期，未写入文件。")


get_announcements = get_anouncements


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    get_announcements(start_year=2022, end_year=2026)
    print("新闻获取完成")
