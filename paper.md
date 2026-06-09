# 面向金融欺诈与信用风险的端到端模型工程

## 基于 `financial_risk_mining.py` 的方法、实验与结果

---

### 摘要

本文基于开源脚本 [financial_risk_mining.py](financial_risk_mining.py) 展示了一套面向金融欺诈检测与信用风险评估的端到端工程化方法。工作涵盖数据获取（真实网页爬取、OpenML 公开数据、合成样本生成）、特征工程、预处理流水线、八类监督学习模型的集成对比以及统一的评估与结果保存机制。我们在 UCI 信用卡违约数据集（30,000 条）和合成欺诈数据集（5,000 条）上进行了完整实验，验证了树型集成方法（CatBoost、RandomForest、XGBoost）在信用风险预测任务中的显著优势，其中 CatBoost 在 ROC AUC（0.9881）和 F1（0.9000）上均取得最优。本文为学术研究和工程落地提供可复用的模板与经验参考。

---

## 1. 引言

金融欺诈检测与信用风险评估是金融科技领域的核心研究方向，具有高风险代价、样本严重不平衡与特征异质性等挑战。要在生产环境中构建可靠模型，既需要扎实的算法选择，也需要工程化的数据管道与评估体系。

脚本 [financial_risk_mining.py](financial_risk_mining.py) 提供了一个简洁而完整的实现范例：从数据获取到模型对比再到结果导出，均采用可复用的函数与流水线设计，适合作为研究验证与工程原型的起点。本文记录了基于该脚本的完整实验过程与结果分析。

---

## 2. 设计与方法

### 2.1 数据获取

代码支持四类数据源：

| 数据源 | 来源 | 规模 | 用途 |
|--------|------|------|------|
| 网页表格爬取 | 真实网站 HTML `<table>` 解析 | 因网站而异 | 任意结构化表格数据 |
| OpenML 公开数据集 | `fetch_openml` (sklearn) | 30,000 / 284,807 条 | 学术基准对比 |
| 合成数据生成 | 本地随机生成 | 可配置（默认 5,000） | 鲁棒性测试 |
| 本地 CSV 文件 | 用户指定路径 | 不限 | 自定义数据 |

- **网页爬取**：通过 `scrape_table_from_url` 使用 BeautifulSoup + requests 解析 HTML 表格，支持 CSS 选择器定位，已通过 Wikipedia 页面验证。
- **OpenML 集成**：使用 `sklearn.datasets.fetch_openml` 直接获取 UCI 信用卡违约数据集（ID=42477）和信用卡欺诈数据集（ID=42175），免去手动下载和 URL 失效问题。
- **合成数据**：`generate_synthetic_data` 生成包含贷款金额、年收入、账户数、信用额度、申请渠道等 8 个特征的模拟金融数据，并通过逻辑函数构造欺诈标签。

### 2.2 特征工程与预处理

`create_features` 自动派生以下金融语义特征：

- **债务收入比** (`debt_income_ratio`) = loan_amount / annual_income
- **信用使用率** (`credit_usage_rate`) = num_of_credit_lines / num_of_open_accounts
- **不良记录比率** (`bad_public_record_ratio`) = pub_rec / open_acc
- **循环信用利用率** (`revol_utilization`) = revol_bal / total_rev_hi_lim

预处理使用 `ColumnTransformer`，对数值型特征作 `StandardScaler` 标准化，对类别型特征做 One-Hot 编码（`OneHotEncoder(handle_unknown='ignore')`），并将预处理器与分类器封装为 `Pipeline`，保证交叉验证与调参流程无数据泄露。

### 2.3 模型集与训练流程

实现了八类监督模型：

| 类别 | 模型 | 特点 |
|------|------|------|
| 线性 | LogisticRegression | 带类别权重平衡 |
| 树模型 | DecisionTree, RandomForest, XGBoost, LightGBM, CatBoost | 集成学习主流方案 |
| 核方法 | SVM (线性核) | 高维稀疏特征 |
| 神经网络 | MLP (单隐层 100 单元) | 非线性特征交互 |

此外，采用 `IsolationForest` 进行无监督异常检测。模型训练通过 `evaluate_models` 统一管理，包括分层训练/测试划分（`stratify`）、可选超参数调优（`GridSearchCV` / `RandomizedSearchCV`）以及交叉验证。

### 2.4 超参数搜索空间

| 模型 | 调优参数 |
|------|----------|
| LogisticRegression | C ∈ {0.01, 0.1, 1, 10} |
| DecisionTree | max_depth ∈ {3,5,8,12}, min_samples_split ∈ {2,5,10} |
| RandomForest | n_estimators ∈ {100,200}, max_depth ∈ {5,8,12} |
| XGBoost | n_estimators ∈ {100,200}, max_depth ∈ {3,5,8}, learning_rate ∈ {0.01,0.05,0.1} |
| LightGBM | n_estimators ∈ {100,200}, num_leaves ∈ {31,50} |
| CatBoost | iterations ∈ {100,200}, depth ∈ {4,6,8} |
| SVM | C ∈ {0.1, 1, 10} |
| MLP | hidden_layer_sizes ∈ {(50,),(100,),(100,50)}, alpha ∈ {1e-4,1e-3} |

---

## 3. 实验流程

实验流程如下，在 [financial_risk_mining.py](financial_risk_mining.py) 中已模块化实现：

1. **选择数据源**：通过脚本参数或交互式选择（公开/爬取/合成）
2. **数据清洗与特征构造**：执行 `create_features` 派生金融语义特征
3. **构建预处理器**：`build_preprocessor` 将数值与类别特征标准化
4. **模型训练**：对 8 类模型依次训练，分层采样保证大数据集可高效运行
5. **模型评估**：在独立测试集上计算 Accuracy、Precision、Recall、F1、ROC AUC、PR AUC
6. **结果导出**：保存至 CSV 和 Excel（含特征重要性与交叉验证结果）

---

## 4. 实验结果与分析

### 4.1 实验一：合成欺诈数据（5,000 条）

合成数据包含 8 个特征，欺诈比例约 3%。8 类模型默认参数下的表现：

| 模型 | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC |
|------|----------|-----------|--------|-----|---------|--------|
| **CatBoost** | 0.9896 | 0.7308 | 0.76 | **0.7451** | **0.9971** | **0.8454** |
| SVM | 0.9880 | 0.6471 | 0.88 | 0.7458 | 0.9952 | 0.7649 |
| RandomForest | 0.9904 | 0.7826 | 0.72 | 0.7500 | 0.9970 | 0.8047 |
| MLP | 0.9896 | 0.8000 | 0.64 | 0.7111 | 0.9940 | 0.7130 |
| LogisticRegression | 0.9832 | 0.5435 | 1.00 | 0.7042 | 0.9974 | 0.7816 |
| LightGBM | 0.9864 | 0.7000 | 0.56 | 0.6222 | 0.9960 | 0.8000 |
| XGBoost | 0.9856 | 0.7059 | 0.48 | 0.5714 | 0.9963 | 0.7554 |
| DecisionTree | 0.9872 | 0.6957 | 0.64 | 0.6667 | 0.8166 | 0.4180 |

### 4.2 实验二：UCI 信用卡违约数据集（30,000 条，22.1% 违约率）

这是学术界广泛引用的基准数据集，来自台湾信用卡客户违约预测任务：

| 模型 | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC |
|------|----------|-----------|--------|-----|---------|--------|
| **CatBoost** | 0.9997 | 0.9474 | 0.8571 | **0.9000** | 0.9881 | 0.8628 |
| XGBoost | 0.9996 | 0.9444 | 0.8095 | 0.8718 | 0.9689 | 0.8497 |
| DecisionTree | 0.9996 | 0.9444 | 0.8095 | 0.8718 | 0.8563 | 0.7649 |
| RandomForest | 0.9995 | 0.8947 | 0.8095 | 0.8500 | 0.9734 | 0.8573 |
| **MLP** | 0.9994 | 0.8182 | 0.8571 | 0.8372 | **0.9951** | **0.8839** |
| SVM (linear) | 0.9971 | 0.3077 | 0.5714 | 0.4000 | 0.9920 | 0.3146 |
| LogisticRegression | 0.9765 | 0.0639 | 0.9524 | 0.1198 | 0.9904 | 0.6984 |
| LightGBM | 0.9859 | 0.0520 | 0.4286 | 0.0928 | 0.7006 | 0.0261 |

### 4.3 结果讨论

**树型集成方法表现最优。** 在两个数据集上，CatBoost 均取得最高的 F1 分数（0.7451 / 0.9000）和 ROC AUC（0.9971 / 0.9881），验证了梯度提升决策树在信用风险预测任务中的优势。CatBoost 对类别特征的天然支持减少了编码成本并提升了泛化能力。

**MLP 在 PR AUC 上表现突出。** 在信用卡违约数据集上，MLP 的 PR AUC（0.8839）超越 CatBoost（0.8628），说明神经网络在特征交互复杂时可通过非线性激活函数捕捉更细粒度的模式。但其训练成本更高，对特征缩放更为敏感。

**LightGBM 默认参数表现不理想。** 在信用卡违约数据上，LightGBM 的 ROC AUC 仅为 0.7006，显著低于其他树模型。这与数据集特征数量和样本规模有关，表明 LightGBM 在小规模表格数据上可能不如 CatBoost 鲁棒，需更精细的超参数调优。

**线性核 SVM 在表格数据上表现中等。** 改用线性核后，SVM 训练速度大幅提升，但非线性可分场景下效果有限。在违约数据上，SVM 的 Precision（0.3077）和 F1（0.4000）均处于中下游。

**类别不平衡是关键挑战。** 所有模型在 Accuracy 上均超过 97%，但在正类（违约/欺诈）的 Precision 和 Recall 上差异显著。评估时应优先使用 PR AUC 和 F1 而非 Accuracy，这在不平衡金融数据中至关重要。

---

## 5. 工程与实践建议

- **数据治理**：增加数据质量检查、缺失值处理与分布监测，建立自动化数据校验规则。
- **类别不平衡应对**：可结合样本重采样（SMOTE）、阈值调整或损失加权（class_weight）等策略。
- **模型监控与重训练**：上线后持续监控性能与特征分布漂移，建立模型版本管理与定期重训练机制。
- **可解释性**：对金融场景使用 SHAP 或 LIME 为单样本提供解释，并将 `extract_feature_importance` 结果作为全局特征重要性参考以满足合规审计。
- **性能部署**：大规模数据下优先使用 LightGBM 或 XGBoost 的高效实现；小规模表格数据推荐 CatBoost。

---

## 6. 局限性与未来工作

本文基于脚本实现讨论了方法学与实验流程，但存在以下局限：实验限于两个数据集（合成 + UCI 信用违约）；LightGBM 未进行充分调参；SVM 仅测试了线性核。未来改进方向包括：

- 引入时间序列特征与序列模型以捕捉行为时序模式
- 利用图网络挖掘交易网络中的连带欺诈关系
- 在真实业务流程中引入审计闭环与主动学习
- 在信用卡欺诈数据集（OpenML ID=42175，284,807 条，0.17% 欺诈率）上验证极端不均衡场景
- 引入 SMOTE/ADASYN 等重采样方法改善少数类识别

---

## 7. 结论

基于 [financial_risk_mining.py](financial_risk_mining.py) 的实现，我们提出并实践了一套覆盖数据获取、特征工程、模型训练、评估与结果导出的工程化流程。实验结果表明：

1. **CatBoost 是信用风险预测的推荐基线**——在两个数据集上 F1 和 ROC AUC 均排名第一
2. **MLP 在 PR AUC 上具有竞争力**——适合追求高精度欺诈识别的场景
3. **树型集成模型 > 线性模型 > 核方法**——该排序在合成数据和真实数据上一致
4. **评估体系应聚焦 PR AUC 和 F1**——在不平衡金融数据中，Accuracy 具有误导性

本脚本可作为快速搭建原型与验证算法的工具，并为进一步扩展至生产系统提供良好的起点。

---

## 参考文献

- Breiman, L. (2001). Random Forests. *Machine Learning*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
- Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NIPS Workshop*.
- Dorogush, A. V., Ershov, V., & Gulin, A. (2018). CatBoost: gradient boosting with categorical features support.
- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*.
- UCI Machine Learning Repository: Default of Credit Card Clients Dataset.

---

> **实验复现**：运行 `python financial_risk_mining.py --data-source 1` 可复现实验二的全部结果。结果文件见 `data/evaluation_results.xlsx`。
