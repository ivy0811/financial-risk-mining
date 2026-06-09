# 金融欺诈与信用风险评估 — 端到端模型工程

基于 8 种机器学习模型的金融风险预测对比实验，支持真实网页爬取、OpenML 公开数据集和合成数据。

## 快速开始

```bash
pip install -r requirements.txt

# 实验一：UCI 信用卡违约数据集（30,000 条）— 🔥 推荐
python financial_risk_mining.py --data-source 1

# 实验二：合成欺诈数据（5,000 条）
python financial_risk_mining.py --data-source 3

# 实验三：爬取真实网页表格数据
python financial_risk_mining.py --scrape-url "https://en.wikipedia.org/wiki/List_of_countries_by_credit_rating" --save-scraped

# 完整对比 + 超参数调优
python financial_risk_mining.py --data-source 1 --tune --cv-folds 5 --save-tuning
```

## 数据来源

| 编号 | 数据来源 | 规模 | 获取方式 |
|------|----------|------|----------|
| 1 | UCI 信用卡违约（Credit Default） | 30,000 条 | `fetch_openml` 自动下载 |
| 2 | 信用卡欺诈（Credit Card Fraud） | 284,807 条 | `fetch_openml` 自动下载 |
| 3 | 合成欺诈数据 | 5,000 条 | 本地随机生成 |
| — | 任意网页 HTML 表格 | 不限 | `--scrape-url` 参数 |

## 模型列表

| 模型 | 类型 |
|------|------|
| LogisticRegression | 线性模型 |
| DecisionTree | 决策树 |
| RandomForest | 集成—Bagging |
| XGBoost | 集成—Boosting |
| LightGBM | 集成—Boosting |
| **CatBoost** | 集成—Boosting（🥇 最佳） |
| SVM (linear) | 核方法 |
| MLP | 神经网络 |

## 评估指标

Accuracy、Precision、Recall、F1 Score、ROC AUC、PR AUC、交叉验证 (CV)

## 实验结果摘要

### UCI 信用卡违约数据集（30,000 条）

| 模型 | F1 | ROC AUC | PR AUC |
|------|-----|---------|--------|
| **CatBoost** | **0.9000** | **0.9881** | 0.8628 |
| XGBoost | 0.8718 | 0.9689 | 0.8497 |
| MLP | 0.8372 | **0.9951** | **0.8839** |
| RandomForest | 0.8500 | 0.9734 | 0.8573 |
| SVM | 0.4000 | 0.9920 | 0.3146 |

详细结果见 [`data/evaluation_results.xlsx`](data/evaluation_results.xlsx)。

## 项目结构

```
├── financial_risk_mining.py   # 主脚本：数据获取 + 8模型对比
├── scripts/
│   └── scrape_ftc.py          # FTC 执法数据爬虫
├── data/
│   ├── evaluation_results.csv  # 模型对比结果
│   └── evaluation_results.xlsx # 含特征重要性 + 调参记录
├── paper.md                   # 学术论文（含完整实验分析）
├── requirements.txt           # Python 依赖
└── README.md
```

## 命令行参数

```
--data-source {1,2,3}      数据来源编号
--scrape-url URL            爬取网页表格
--scrape-selector SELECTOR  CSS 选择器（可选）
--save-scraped              保存爬取数据
--target COLUMN             目标列名
--test-size FLOAT           测试集比例（默认 0.25）
--tune                      启用超参数调优
--cv-folds N                交叉验证折数（默认 5）
--search-method {grid,random}  调参方法
--save-tuning               保存调参结果到 Excel
--max-samples N             最大样本数，超出则分层采样（默认 50000）
--random-state N            随机种子（默认 42）
```

## 论文

完整学术论文见 [`paper.md`](paper.md)，包含方法设计、实验流程和结果分析。

## 依赖

- Python ≥ 3.10
- pandas, numpy, scikit-learn, xgboost, lightgbm, catboost
- requests, beautifulsoup4, lxml, openpyxl

## License

MIT
