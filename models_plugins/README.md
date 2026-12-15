# 模型插件目录（models_plugins）

把符合协议的 `.py` 文件放进本目录，重启后会在**「切换预测模型 → 模型池」**里出现。
第三方插件**默认不启用**，需你在模型池手动勾选，才会参与计算/报告/评分。

## 安全说明
- 插件是本机 Python 代码，拥有与本程序相同的权限，请只放入你信任的来源；
- 插件加载失败、接口版本不符、id 与内置模型重名、字段缺失时，会被**自动跳过并在模型池标红**，不影响内置模型和主程序；
- 文件名以 `_` 开头（如 `_template.py`）视为模板/停用，不会被加载。

## 协议（接口版本 API_VERSION = 1）
每个插件模块需定义：
- `API_VERSION = 1`
- `PLUGIN_MODELS = [ {...模型规格...}, ... ]`，每项字段：
  - `id`（必填，小写字母开头、仅小写字母数字下划线，**不得与内置重名**）
  - `name` / `short`（必填，展示名/短名）
  - `kind`（必填）：`vector`（规则向量化）/ `ml`（需训练）/ `derived`（派生合成）
  - `desc` / `ref` / `style`：说明、参考来源、风格
  - vector 模型：`entry` = 本模块内概率函数名，函数签名 `probs(dfi, ctx) -> np.ndarray`
    （输出与 K 线等长的"未来 20 日上涨概率 0~1"序列，**只能用截至当日的数据，禁止未来函数**）
  - ml 模型：`trainer` = 本模块内类名，类需实现 `fit(X,y)` 与 `predict_proba(X)`；
    可配 `retrain_every`（每隔多少检验点重训）、`min_train`（最少训练样本）、`params`
  - derived 模型：`parts` = 子模型 id 列表
- 复制 `_template.py` 为如 `my_model.py` 后修改即可（去掉文件名开头的 `_`）。

## 内置模型 id（不可重名）
`rule` 规则多因子、`logreg` 逻辑回归、`nn` 神经网络、`momentum` 动量、`meanrev` 均值回归、`ensemble` 集成投票。

## 已安装插件（v8.7.0）
- `classic_ml.py`：`knn` K近邻、`svm` 线性SVM（参考 sklearn，纯 numpy 重写）；
- `ar_timeseries.py`：`ar` AR5 自回归（参考 statsmodels ARIMA 的 AR 项）；
- `bayes_boost.py`：`nb` 高斯朴素贝叶斯、`ada` AdaBoost 决策桩（参考 sklearn）；
- `linear_classics.py`：`ridge` 岭回归、`lda` 线性判别、`perceptron` 感知机、`pcr` 主成分回归、`rda` 正则判别（参考 sklearn Ridge/LDA/Perceptron/PCR 与 Friedman RDA）；
- `gbrt_trees.py`：`gbrt` 梯度提升回归树（参考 sklearn GradientBoostingRegressor / GBDT from scratch）。
- `regime_hmm.py`：`hmm` 隐马尔可夫状态切换（3状态高斯EM，参考 hmmlearn.GaussianHMM）；

十二者均为 vector、默认启用；特征最长回溯 120 日，以适配实盘单次 260 根窗口（避免长窗口特征在实盘无法成熟）。

## 数据与调用约定
- 插件模型的回测战绩、实盘记录、信用分一律以其 `id` 为主键单独存储，与其它模型互不串用；
- 停用插件只是从启用集移除，不会删除它已产生的任何历史战绩；删除插件文件后，旧记录保留并在界面标注"模型已卸载"。
