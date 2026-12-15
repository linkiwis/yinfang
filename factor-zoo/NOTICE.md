# 第三方代码声明 — factor-zoo

本目录（`factor-zoo/`）的因子定义与评测引擎代码**不是本项目原创**，来源如下：

- 上游项目：Vibe-Trading v0.1.19
- 上游仓库：<https://github.com/HKUDS/Vibe-Trading>
- 上游许可：MIT License
- 抽取日期：2026-11-14
- 抽取范围：原 `agent/src/factors/`、`agent/src/skills/{alpha-zoo,factor-research,multi-factor}`

## 与「因坊」本体程序的关系

因坊本体（`us_stock_predictor/`）**不 import 本目录**。本体的因子计算由
`factor_operators.py`、`factor_zoo_runtime.py`、`factor_zoo_c13.py` 独立实现，
轴约定与本目录一致但代码为重写。本目录作为因子定义参考与外部评测工具保留。

## 许可

上游以 MIT 发布，下列全文适用于本目录全部文件。因坊本体以 AGPL-3.0 发布，
但就本目录而言 MIT 条款继续有效——你可以仅就本目录按 MIT 使用、修改、分发，
不必承担 AGPL 的开源义务。

```
MIT License

Copyright (c) Vibe-Trading contributors (HKUDS, The University of Hong Kong)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

> 版权行的确切措辞以上游仓库 `LICENSE` 原文为准；此处按上游 MIT 声明概括，
> 条款文本未作任何改动。

## 子库另有声明

`factors/zoo/` 下四个子库各自保留了原始许可与出处说明，其效力优先于本文件：

- `alpha101/LICENSE.md` — Kakushadze《101 Formulaic Alphas》, arXiv:1601.00991
- `gtja191/LICENSE.md` — 国泰君安证券 2017 研报附录所列 191 个公式
- `qlib158/LICENSE.md` + `NOTICE` — 微软 Qlib Alpha158（Apache-2.0，pinned commit 见文件内）
- `academic/LICENSE.md` — 学术因子出处（CAPM / Fama-French / Carhart 等）

`qlib158` 源自 Apache-2.0，与 AGPL-3.0 兼容；其 NOTICE 要求的归属声明已随目录保留。
