"""
传统机器学习模型模块 - TF-IDF / BoW + SVM / Naive Bayes
"""
import os
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import SVC, LinearSVC
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# ==================== 评估指标计算 ====================
def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    """计算并打印分类评估指标"""
    results = {
        'model': model_name,
        # 准确率 Accuracy：预测正确样本 / 全部样本
        'accuracy': accuracy_score(y_true, y_pred),
        # 精确率 Precision: 预测为正且真实为正 / 所有预测为正的样本。
        'precision': precision_score(y_true, y_pred, average='binary'),# 仅计算标签为 1 的精确率
        # 召回率 Recall（查全率）：预测为正且真实为正 / 所有真实为正的样本。
        'recall': recall_score(y_true, y_pred, average='binary'),
        # F1 分数：精确率和召回率的调和平均数，平衡两个指标。
        'f1': f1_score(y_true, y_pred, average='binary'),
    }
    
    if y_prob is not None: # 仅有预测概率时才能计算
        # 计算 AUC 值并存入 results 字典
        results['auc'] = roc_auc_score(y_true, y_prob)

    print(f"\n{'=' * 50}")
    print(f"模型: {model_name}")
    print(f"{'=' * 50}")
    print(f"  准确率 (Accuracy):  {results['accuracy']:.4f}")
    print(f"  精确率 (Precision): {results['precision']:.4f}")
    print(f"  召回率 (Recall):    {results['recall']:.4f}")
    print(f"  F1分数 (F1):       {results['f1']:.4f}")
    if y_prob is not None:
        print(f"  AUC-ROC:            {results['auc']:.4f}")

    print(f"\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=['消极', '积极']))

    return results


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """绘制混淆矩阵"""
    # 计算混淆矩阵，返回二维数组 cm
    cm = confusion_matrix(y_true, y_pred)

    # 可视化混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
    plt.title(title, fontsize=14)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] 混淆矩阵已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_roc_curve(y_true, y_prob, title="ROC Curve", save_path=None):
    """绘制ROC曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # 计算 AUC 值：ROC 曲线下面积，取值 0~1。
    # 越接近 1 代表模型区分正负情感能力越强；0.5 代表模型和随机猜测无区别。
    auc = roc_auc_score(y_true, y_prob)

    # 可视化二分类模型的区分能力
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] ROC曲线已保存: {save_path}")
    else:
        plt.show()
    plt.close()


# ==================== 特征提取 ====================
class FeatureExtractor:
    """特征提取器"""

    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        # 实例化 TF-IDF 向量化器
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range, # 同时提取一、二元词组
            min_df=2, # 忽略出现少于 2 次的词
            max_df=0.95, # 忽略出现超过 95% 文档的词
            sublinear_tf=True # 对词频取对数，降低高频词的权重
        )

        # BoW（词袋模型）向量化器：单纯统计词语出现次数
        self.bow = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95
        )

    def fit_transform_tfidf(self, texts):
        # 学习词表 + 计算 IDF + 转换文本
        return self.tfidf.fit_transform(texts) 

    def transform_tfidf(self, texts):
        return self.tfidf.transform(texts)  # 仅转换

    def fit_transform_bow(self, texts):
        return self.bow.fit_transform(texts)

    def transform_bow(self, texts):
        return self.bow.transform(texts)

    def save(self, path):
        with open(path, 'wb') as f:
            # 保存训练好的 TF-IDF 、BoW 向量化器对象
            pickle.dump({'tfidf': self.tfidf, 'bow': self.bow,
                         'max_features': self.max_features, 'ngram_range': self.ngram_range}, f)

    def load(self, path):
        with open(path, 'rb') as f:
            # 反序列化，还原成字典
            data = pickle.load(f)
        self.tfidf = data['tfidf']
        self.bow = data['bow']
        self.max_features = data['max_features']
        self.ngram_range = data['ngram_range']


# ==================== 模型训练 ====================
class TraditionalMLModels:
    """传统机器学习模型集合"""

    def __init__(self):
        self.models = {}
        self.results = []

    def build_models(self):
        """构建所有传统模型"""
        self.models = {
            'SVM (TF-IDF)': Pipeline([ # 完整 Pipeline 流水线
                # 1、文本向量化
                ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True)), # 对词频取对数，降低高频词的权重
                # 2、分类器      正则化系数  最大迭代次数  固定随机种子
                ('clf', LinearSVC(C=1.0, max_iter=2000, random_state=42))
            ]),
            'Naive Bayes (BoW)': Pipeline([
                ('bow', CountVectorizer(max_features=5000, ngram_range=(1, 2),
                                        min_df=2)),
                ('clf', MultinomialNB(alpha=0.1)) # 拉普拉斯平滑
            ]),
            'Logistic Regression (TF-IDF)': Pipeline([
                ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True)),
                ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
            ]),
            'Complement NB (BoW)': Pipeline([
                ('bow', CountVectorizer(max_features=5000, ngram_range=(1, 2),
                                        min_df=2)),
                ('clf', ComplementNB(alpha=0.1))
            ]),
        }
                        #      训练文本  训练标签  测试文本  测试标签
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """训练并评估所有模型"""
        self.build_models()
        all_results = []
        trained_models = {}

        print("\n" + "=" * 60)
        print("Step 2: 传统机器学习模型训练与评估")
        print("=" * 60)

        for name, model in self.models.items():
            print(f"\n>>> 正在训练: {name}")
            start_time = time.time()

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            trained_models[name] = model

            # 尝试获取概率
            y_prob = None
            if hasattr(model, 'predict_proba'):
                try:
                    y_prob = model.predict_proba(X_test)[:, 1]
                except Exception:
                    pass

            train_time = time.time() - start_time
            result = evaluate_model(y_test, y_pred, y_prob, name)
            result['train_time'] = train_time
            all_results.append(result)

            # 保存混淆矩阵
            cm_path = os.path.join(MODELS_DIR, f'cm_{name.replace(" ", "_").replace("(", "").replace(")", "")}.png')
            plot_confusion_matrix(y_test, y_pred, f"{name} - Confusion Matrix", cm_path)

            if y_prob is not None:
                roc_path = os.path.join(MODELS_DIR, f'roc_{name.replace(" ", "_").replace("(", "").replace(")", "")}.png')
                plot_roc_curve(y_test, y_prob, f"{name} - ROC Curve", roc_path)

            print(f"    训练时间: {train_time:.2f}秒")

        # 汇总对比
        print("\n" + "=" * 60)
        print("模型性能汇总")
        print("=" * 60)
        summary_df = pd.DataFrame(all_results)
        # 按 F1 分数降序排序，效果最好的模型排在表格最上方
        summary_df = summary_df.sort_values('f1', ascending=False)
        print(summary_df[['model', 'accuracy', 'precision', 'recall', 'f1', 'train_time']].to_string(index=False))

        # 保存最佳模型
        best_idx = summary_df['f1'].idxmax()
        best_model_name = summary_df.loc[best_idx, 'model']
        print(f"\n最佳模型: {best_model_name} (F1={summary_df.loc[best_idx, 'f1']:.4f})")

        best_model = trained_models[best_model_name]
        self.save_model(best_model, best_model_name.replace(' ', '_'))

        if 'SVM (TF-IDF)' in trained_models:
            svm_pipeline = trained_models['SVM (TF-IDF)']
            self.save_model(svm_pipeline.named_steps['clf'], 'SVM_(TF-IDF)')
            with open(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'), 'wb') as f:
                pickle.dump({'tfidf': svm_pipeline.named_steps['tfidf']}, f)
            print(f"[OK] TF-IDF向量器已保存: {os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')}")

        bow_pipeline = None
        if 'Naive Bayes (BoW)' in trained_models:
            bow_pipeline = trained_models['Naive Bayes (BoW)']
        elif 'Complement NB (BoW)' in trained_models:
            bow_pipeline = trained_models['Complement NB (BoW)']
        if bow_pipeline is not None:
            with open(os.path.join(MODELS_DIR, 'bow_vectorizer.pkl'), 'wb') as f:
                pickle.dump({'bow': bow_pipeline.named_steps['bow']}, f)
            print(f"[OK] BoW向量器已保存: {os.path.join(MODELS_DIR, 'bow_vectorizer.pkl')}")

        export_models = {
            'Naive Bayes (BoW)': 'Naive_Bayes_(BoW)',
            'Logistic Regression (TF-IDF)': 'Logistic_Regression_(TF-IDF)',
            'Complement NB (BoW)': 'Complement_NB_(BoW)',
        }
        for model_name, export_name in export_models.items():
            if model_name in trained_models:
                pipeline = trained_models[model_name]
                self.save_model(pipeline.named_steps['clf'], export_name)

        # 保存所有结果
        results_path = os.path.join(MODELS_DIR, 'traditional_ml_results.csv')
        summary_df.to_csv(results_path, index=False)
        print(f"[OK] 结果已保存: {results_path}")

        self.results = all_results
        return all_results, summary_df

    def save_model(self, model, name, feature_extractor=None):
        """保存模型"""
        path = os.path.join(MODELS_DIR, f'{name}.pkl')
        data = {'model': model, 'feature_extractor': feature_extractor}
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"[OK] 模型已保存: {path}")
        return path

    def load_model(self, name):
        """加载模型"""
        path = os.path.join(MODELS_DIR, f'{name}.pkl')
        with open(path, 'rb') as f:
            data = pickle.load(f)
        return data['model'], data.get('feature_extractor')


# ==================== 主函数 ====================
if __name__ == '__main__':
    print("该模块已切换为真实数据主流程，请使用: python main.py --step 2")
