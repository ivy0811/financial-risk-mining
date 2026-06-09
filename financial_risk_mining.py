import argparse
import os
import urllib.request

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

DATA_OPTIONS = {
    '1': '公开信用风险数据：信用卡违约(CreditDefault)',
    '2': '公开欺诈检测数据：信用卡欺诈(CreditCard Fraud)',
    '3': '合成欺诈数据生成'
}

SAMPLE_DATASETS = {
    '1': {
        'name': '信用卡违约(CreditDefault)',
        'openml_id': 42477,
        'default_target': 'default payment next month'
    },
    '2': {
        'name': '信用卡欺诈(Credit Card Fraud)',
        'openml_id': 42175,
        'default_target': 'Class'
    }
}


def choose_option(prompt: str, options: dict) -> str:
    print('\n' + prompt)
    for key, value in options.items():
        print(f'  {key}. {value}')
    selection = input('请选择编号: ').strip()
    if selection not in options:
        print('输入无效，请重新选择。')
        return choose_option(prompt, options)
    return selection


def download_file(url: str, target_path: str) -> str:
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path):
        print(f'数据文件已存在：{target_path}')
        return target_path

    print(f'正在下载: {url}')
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request) as response, open(target_path, 'wb') as outfile:
        outfile.write(response.read())

    print(f'下载完成: {target_path}')
    return target_path


def load_data(csv_path: str) -> pd.DataFrame:
    if csv_path.startswith('http://') or csv_path.startswith('https://'):
        local_name = os.path.join('data', os.path.basename(csv_path).split('?')[0])
        csv_path = download_file(csv_path, local_name)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'找不到数据文件: {csv_path}')
    return pd.read_csv(csv_path)


def scrape_table_from_url(url: str, selector: str = None) -> pd.DataFrame:
    """从网页中爬取HTML表格数据并转换为DataFrame。"""
    print(f'正在爬取网页数据: {url}')
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'lxml')
    table = soup.select_one(selector) if selector else soup.find('table')
    if table is None:
        raise ValueError('未找到HTML表格，请检查URL或selector。')

    df_list = pd.read_html(str(table))
    if len(df_list) == 0:
        raise ValueError('HTML表格解析失败，请检查网页结构。')

    df = df_list[0]
    df = df.dropna(axis=1, how='all')
    df = df.apply(pd.to_numeric, errors='ignore')
    return df


def generate_synthetic_data(n_samples: int = 5000, fraud_ratio: float = 0.03, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(random_state)
    df = pd.DataFrame({
        'loan_amount': rng.lognormal(mean=10, sigma=0.8, size=n_samples).astype(int),
        'annual_income': rng.lognormal(mean=10.5, sigma=0.7, size=n_samples).astype(int),
        'num_of_open_accounts': rng.randint(1, 15, size=n_samples),
        'num_of_credit_lines': rng.randint(1, 20, size=n_samples),
        'open_acc': rng.randint(1, 25, size=n_samples),
        'pub_rec': rng.randint(0, 5, size=n_samples),
        'loan_term_months': rng.choice([12, 24, 36, 48, 60], size=n_samples),
        'application_channel': rng.choice(['web', 'mobile', 'branch'], size=n_samples)
    })
    score = (
        df['loan_amount'] / (df['annual_income'] + 1e-6)
        + df['pub_rec'] * 0.2
        + (df['num_of_credit_lines'] / (df['num_of_open_accounts'] + 1e-6))
    )
    prob = 1 / (1 + np.exp(-5 * (score - np.percentile(score, 97))))
    df['is_fraud'] = (rng.rand(n_samples) < prob * fraud_ratio * 20).astype(int)
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'loan_amount' in df.columns and 'annual_income' in df.columns:
        df['debt_income_ratio'] = df['loan_amount'] / (df['annual_income'] + 1e-6)
    if 'num_of_credit_lines' in df.columns and 'num_of_open_accounts' in df.columns:
        df['credit_usage_rate'] = df['num_of_credit_lines'] / (df['num_of_open_accounts'] + 1e-6)
    if 'open_acc' in df.columns and 'pub_rec' in df.columns:
        df['bad_public_record_ratio'] = df['pub_rec'] / (df['open_acc'] + 1e-6)
    if 'total_rev_hi_lim' in df.columns and 'revol_bal' in df.columns:
        df['revol_utilization'] = df['revol_bal'] / (df['total_rev_hi_lim'] + 1e-6)
    return df


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ], remainder='drop')


def build_supervised_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        ))
    ])


def build_xgboost_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1
        ))
    ])


def build_lgbm_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LGBMClassifier(
            objective='binary',
            random_state=42,
            n_jobs=-1
        ))
    ])


def build_catboost_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', CatBoostClassifier(
            verbose=0,
            random_seed=42
        ))
    ])


def build_logistic_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            solver='liblinear',
            class_weight='balanced',
            random_state=42
        ))
    ])


def build_decision_tree_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(
            max_depth=8,
            random_state=42
        ))
    ])


def build_svc_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', SVC(
            kernel='linear',
            probability=True,
            class_weight='balanced',
            random_state=42,
            max_iter=2000
        ))
    ])


def build_mlp_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', MLPClassifier(
            hidden_layer_sizes=(100, ),
            max_iter=300,
            random_state=42
        ))
    ])


def get_param_distributions(name: str) -> dict:
    if name == 'LogisticRegression':
        return {'classifier__C': [0.01, 0.1, 1, 10]}
    if name == 'DecisionTree':
        return {
            'classifier__max_depth': [3, 5, 8, 12],
            'classifier__min_samples_split': [2, 5, 10]
        }
    if name == 'RandomForest':
        return {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [5, 8, 12],
            'classifier__min_samples_split': [2, 5, 10]
        }
    if name == 'XGBoost':
        return {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [3, 5, 8],
            'classifier__learning_rate': [0.01, 0.05, 0.1]
        }
    if name == 'LightGBM':
        return {
            'classifier__n_estimators': [100, 200],
            'classifier__num_leaves': [31, 50],
            'classifier__learning_rate': [0.01, 0.05, 0.1]
        }
    if name == 'CatBoost':
        return {
            'classifier__iterations': [100, 200],
            'classifier__depth': [4, 6, 8],
            'classifier__learning_rate': [0.01, 0.05, 0.1]
        }
    if name == 'SVM':
        return {
            'classifier__C': [0.1, 1, 10]
        }
    if name == 'MLP':
        return {
            'classifier__hidden_layer_sizes': [(50,), (100,), (100, 50)],
            'classifier__alpha': [1e-4, 1e-3, 1e-2]
        }
    return {}


def tune_model(pipeline: Pipeline, name: str, X_train: pd.DataFrame, y_train: pd.Series,
               cv_folds: int, search_method: str, random_state: int):
    param_dist = get_param_distributions(name)
    if not param_dist:
        print(f'未定义 {name} 的调参空间，跳过调参。')
        pipeline.fit(X_train, y_train)
        return pipeline, None

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    if search_method == 'grid':
        search = GridSearchCV(pipeline, param_dist, cv=cv, scoring='roc_auc', n_jobs=-1)
    else:
        n_iter = min(10, max(1, sum(len(v) for v in param_dist.values())))
        search = RandomizedSearchCV(pipeline, param_distributions=param_dist,
                                    n_iter=n_iter, cv=cv, scoring='roc_auc',
                                    n_jobs=-1, random_state=random_state)
    search.fit(X_train, y_train)
    print(f'{name} 最佳参数: {search.best_params_}')
    return search.best_estimator_, search


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    classifier = pipeline.named_steps['classifier']
    if not hasattr(classifier, 'feature_importances_'):
        return pd.DataFrame(columns=['feature', 'importance'])

    preprocessor = pipeline.named_steps['preprocessor']
    feature_names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == 'num' and cols:
            feature_names.extend(cols)
        elif name == 'cat' and cols:
            onehot = transformer.named_steps['onehot']
            feature_names.extend(onehot.get_feature_names_out(cols).tolist())

    if len(feature_names) != len(classifier.feature_importances_):
        feature_names = [f'feature_{i}' for i in range(len(classifier.feature_importances_))]

    return pd.DataFrame({
        'feature': feature_names,
        'importance': classifier.feature_importances_
    }).sort_values('importance', ascending=False)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': np.mean(y_pred == y_test),
        'precision': None,
        'recall': None,
        'f1_score': None,
        'roc_auc': None,
        'pr_auc': None
    }

    report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    if '1' in report:
        metrics['precision'] = report['1']['precision']
        metrics['recall'] = report['1']['recall']
        metrics['f1_score'] = report['1']['f1-score']
    elif 'fraud' in report:
        fraud_label = 'fraud'
        metrics['precision'] = report[fraud_label]['precision']
        metrics['recall'] = report[fraud_label]['recall']
        metrics['f1_score'] = report[fraud_label]['f1-score']

    print('\n=== 模型评估 ===')
    print(classification_report(y_test, y_pred, digits=4))
    print('混淆矩阵:')
    print(confusion_matrix(y_test, y_pred))

    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
        metrics['pr_auc'] = average_precision_score(y_test, y_prob)
        print('ROC AUC:', metrics['roc_auc'])
        print('PR AUC:', metrics['pr_auc'])

    return metrics


def run_supervised(df: pd.DataFrame, target_column: str, test_size: float, random_state: int) -> Pipeline:
    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column])
    preprocessor = build_preprocessor(X)
    pipeline = build_supervised_pipeline(preprocessor)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipeline.fit(X_train, y_train)
    evaluate_model(pipeline, X_test, y_test)
    return pipeline


def run_anomaly_detection(df: pd.DataFrame, target_column: str = None) -> None:
    X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df.copy()
    X = X.select_dtypes(include=['int64', 'float64'])
    model = IsolationForest(random_state=42, contamination=0.02)
    model.fit(X)
    scores = model.decision_function(X)
    anomalies = model.predict(X) == -1

    print('\n=== 异常检测结果 ===')
    print(f'检测到异常样本数量: {anomalies.sum()} / {len(X)}')
    if target_column and target_column in df.columns:
        y_true = df[target_column].astype(int)
        if y_true.nunique() > 1:
            print('异常检测与标签对比:')
            print('欺诈样本占比:', y_true.mean())
            print('异常检测命中欺诈样本比例:', y_true[anomalies].mean())
    top = np.argsort(scores)[:10]
    print('最可疑样本索引:', top.tolist())


def infer_target_column(df: pd.DataFrame, default_column: str = None) -> str:
    if default_column and default_column in df.columns:
        return default_column
    for name in ['Class', 'default.payment.next.month', 'is_fraud', 'fraud', 'default_flag']:
        if name in df.columns:
            return name
    raise ValueError('无法自动识别目标列，请通过 --target 参数指定标签列名。')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='欺诈借贷方向风险评估脚本')
    parser.add_argument('--csv', help='输入CSV文件路径')
    parser.add_argument('--scrape-url', help='要爬取的网页URL（需包含HTML表格数据）')
    parser.add_argument('--scrape-selector', help='HTML表格CSS选择器，例如 table.data')
    parser.add_argument('--save-scraped', action='store_true', help='保存爬取的数据到 data/scraped_data.csv')
    parser.add_argument('--target', help='目标标签列名')
    parser.add_argument('--data-source', choices=DATA_OPTIONS.keys(), help='数据来源编号')
    parser.add_argument('--test-size', type=float, default=0.25, help='测试集比例')
    parser.add_argument('--random-state', type=int, default=42, help='随机种子')
    parser.add_argument('--tune', action='store_true', help='启用模型超参数调优')
    parser.add_argument('--cv-folds', type=int, default=5, help='交叉验证折数，启用交叉验证评估')
    parser.add_argument('--search-method', choices=['grid', 'random'], default='random', help='调参搜索方法')
    parser.add_argument('--save-tuning', action='store_true', help='保存超参数搜索结果到Excel')
    parser.add_argument('--max-samples', type=int, default=50000, help='最大训练样本数（超过则分层采样）')
    return parser.parse_args()


def evaluate_models(df: pd.DataFrame, target_column: str, test_size: float, random_state: int,
                    tune: bool = False, cv_folds: int = 5, search_method: str = 'random',
                    save_tuning: bool = False) -> None:
    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column])
    preprocessor = build_preprocessor(X)

    pipelines = {
        'LogisticRegression': build_logistic_pipeline(preprocessor),
        'DecisionTree': build_decision_tree_pipeline(preprocessor),
        'RandomForest': build_supervised_pipeline(preprocessor),
        'XGBoost': build_xgboost_pipeline(preprocessor),
        'LightGBM': build_lgbm_pipeline(preprocessor),
        'CatBoost': build_catboost_pipeline(preprocessor),
        'SVM': build_svc_pipeline(preprocessor),
        'MLP': build_mlp_pipeline(preprocessor)
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if cv_folds and cv_folds > 1 else None
    results = []
    importance_sheets = {}

    tuning_sheets = {}
    for name, pipeline in pipelines.items():
        print(f'\n=== {name} 训练与评估 ===')
        search = None
        if tune:
            pipeline, search = tune_model(pipeline, name, X_train, y_train, cv_folds, search_method, random_state)
        else:
            pipeline.fit(X_train, y_train)

        if save_tuning and search is not None:
            tuning_sheets[name] = pd.DataFrame(search.cv_results_)

        metrics = evaluate_model(pipeline, X_test, y_test)

        if cv is not None:
            cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
            metrics['cv_mean_auc'] = np.mean(cv_scores)
            metrics['cv_std_auc'] = np.std(cv_scores)
            print(f'CV ROC AUC: mean={metrics["cv_mean_auc"]:.4f}, std={metrics["cv_std_auc"]:.4f}')
        else:
            metrics['cv_mean_auc'] = None
            metrics['cv_std_auc'] = None

        metrics['model'] = name
        results.append(metrics)

        importance_df = extract_feature_importance(pipeline)
        importance_df['model'] = name
        importance_sheets[name] = importance_df
        if not importance_df.empty:
            print(f'\n{name} 特征重要性 TOP 10:')
            print(importance_df.head(10).to_string(index=False))

    results_df = pd.DataFrame(results)
    results_df = results_df[['model', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc', 'cv_mean_auc', 'cv_std_auc']]

    best_model_col = 'roc_auc' if results_df['roc_auc'].notna().any() else 'pr_auc'
    best_idx = results_df[best_model_col].idxmax()
    best_model = results_df.loc[best_idx]
    print('\n=== 最佳模型 ===')
    print(best_model.to_string())

    print('\n=== 模型对比结果 ===')
    print(results_df.to_string(index=False))

    os.makedirs('data', exist_ok=True)
    csv_path = os.path.join('data', 'evaluation_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f'已保存评估结果到: {csv_path}')

    excel_path = os.path.join('data', 'evaluation_results.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Summary', index=False)
        pd.DataFrame([best_model]).to_excel(writer, sheet_name='BestModel', index=False)
        for name, importance_df in importance_sheets.items():
            if not importance_df.empty:
                importance_df.to_excel(writer, sheet_name=f'{name}_importance', index=False)
        if save_tuning:
            for name, tuning_df in tuning_sheets.items():
                tuning_df.to_excel(writer, sheet_name=f'{name}_tuning', index=False)
    print(f'已保存评估结果和特征重要性到: {excel_path}')


def main() -> None:
    args = parse_args()
    data_source = args.data_source or choose_option('请选择数据来源', DATA_OPTIONS)

    if args.scrape_url:
        df = scrape_table_from_url(args.scrape_url, args.scrape_selector)
        target_column = args.target or infer_target_column(df)
        if args.save_scraped:
            os.makedirs('data', exist_ok=True)
            scraped_path = os.path.join('data', 'scraped_data.csv')
            df.to_csv(scraped_path, index=False)
            print(f'已保存爬取数据到: {scraped_path}')
    elif data_source in SAMPLE_DATASETS:
        dataset = SAMPLE_DATASETS[data_source]
        openml_id = dataset['openml_id']
        target_column = args.target or dataset['default_target']
        print(f'正在从 OpenML 加载数据集 (ID={openml_id}): {dataset["name"]}')
        bunch = fetch_openml(data_id=openml_id, as_frame=True, parser='auto')
        df = bunch.frame
        # OpenML may name the target column differently; unify it
        if target_column not in df.columns and bunch.target.name:
            df[target_column] = bunch.target
        print(f'数据集加载完成: {df.shape[0]} 行, {df.shape[1]} 列')
    elif args.csv:
        csv_path = args.csv
        df = load_data(csv_path)
        target_column = args.target or infer_target_column(df)
    else:
        print('当前选择合成数据，正在生成样本...')
        df = generate_synthetic_data()
        target_column = args.target or 'is_fraud'

    if not args.scrape_url:
        print(f'使用数据源: {DATA_OPTIONS.get(data_source, "合成数据")}')
    print(f'目标标签列: {target_column}')

    # 大数据集分层采样，防止SVM等模型卡死
    if args.max_samples and len(df) > args.max_samples:
        from sklearn.model_selection import train_test_split as tts_sample
        print(f'数据集过大 ({len(df)} 行)，分层采样至 {args.max_samples} 行...')
        df, _ = tts_sample(df, train_size=args.max_samples,
                           stratify=df[target_column], random_state=args.random_state)
        print(f'采样完成: {len(df)} 行')

    df = create_features(df)

    print('\n开始评估模型：多个算法对比')
    evaluate_models(df, target_column, args.test_size, args.random_state,
                    tune=args.tune, cv_folds=args.cv_folds, search_method=args.search_method,
                    save_tuning=args.save_tuning)

    print('\n流程完成。已完成模型对比评估。')


if __name__ == '__main__':
    main()
