# -*- coding: utf-8 -*-
"""源码用户入口：转调 us_stock_predictor.csv_import（与软件内按钮同一套逻辑）。

用法：
    python 工具/导入行情.py <csv或目录> [--symbol AAPL] [--dry-run]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from us_stock_predictor.csv_import import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
