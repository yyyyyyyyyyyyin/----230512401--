"""
评估与可视化模块 - 模型对比分析、词云生成、混淆矩阵对比
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
EVAL_DIR = os.path.join(PROJECT_DIR, 'evaluation')
os.makedirs(EVAL_DIR, exist_ok=True)


# ==================== 词云生成 ====================
def generate_wordcloud(texts, labels=None, label=1, save_path=None, title="Word Cloud"):
    """生成词云"""
    if isinstance(texts, pd.Series):
        texts = texts.tolist()

    if labels is not None:
        texts = [t for t, l in zip(texts, labels) if l == label]

    text = ' '.join(texts)
    if not text.strip():
        print("[警告] 文本为空，跳过词云生成")
        return

    font_path = None
    # 尝试常见中文字体
    possible_fonts = [
        'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/msyh.ttc',
        'C:/Windows/Fonts/simsun.ttc',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    ]
    for fp in possible_fonts:
        if os.path.exists(fp):
            font_path = fp
            break

    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        font_path=font_path,
        max_words=200,
        max_font_size=100,
        random_state=42,
        collocations=False
    )
    wc.generate(text)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=16, pad=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"[OK] 词云已保存: {save_path}")
    plt.close()


# ==================== 模型性能对比 ====================
def compare_all_models(traditional_results=None, deep_results=None, bert_results=None,
                       save_path=None):
    """对比所有模型的性能"""
    rows = []

    if traditional_results:
        for r in traditional_results:
            rows.append({
                '模型': r.get('model', 'Unknown'),
                '类型': '传统ML',
                '准确率': round(r.get('accuracy', 0), 4),
                '精确率': round(r.get('precision', 0), 4),
                '召回率': round(r.get('recall', 0), 4),
                'F1分数': round(r.get('f1', 0), 4),
                'AUC': round(r.get('auc', 0), 4),
            })

    if deep_results is not None:
        if isinstance(deep_results, list):
            for r in deep_results:
                rows.append({
                    '模型': r.get('model', 'Unknown'),
                    '类型': '深度学习',
                    '准确率': round(r.get('accuracy', 0), 4),
                    '精确率': round(r.get('precision', 0), 4),
                    '召回率': round(r.get('recall', 0), 4),
                    'F1分数': round(r.get('f1', 0), 4),
                    'AUC': round(r.get('auc', 0), 4),
                })
        elif isinstance(deep_results, pd.DataFrame):
            for _, row in deep_results.iterrows():
                rows.append({
                    '模型': row.get('model', 'Unknown'),
                    '类型': '深度学习',
                    '准确率': round(row.get('accuracy', 0), 4),
                    '精确率': round(row.get('precision', 0), 4),
                    '召回率': round(row.get('recall', 0), 4),
                    'F1分数': round(row.get('f1', 0), 4),
                    'AUC': round(row.get('auc', 0), 4),
                })

    if bert_results is not None:
        if isinstance(bert_results, list):
            for r in bert_results:
                rows.append({
                    '模型': r.get('model', 'BERT-base-Chinese'),
                    '类型': '预训练模型',
                    '准确率': round(r.get('accuracy', 0), 4),
                    '精确率': round(r.get('precision', 0), 4),
                    '召回率': round(r.get('recall', 0), 4),
                    'F1分数': round(r.get('f1', 0), 4),
                    'AUC': round(r.get('auc', 0), 4),
                })
        elif isinstance(bert_results, pd.DataFrame):
            for _, row in bert_results.iterrows():
                rows.append({
                    '模型': row.get('model', 'BERT-base-Chinese'),
                    '类型': '预训练模型',
                    '准确率': round(row.get('accuracy', 0), 4),
                    '精确率': round(row.get('precision', 0), 4),
                    '召回率': round(row.get('recall', 0), 4),
                    'F1分数': round(row.get('f1', 0), 4),
                    'AUC': round(row.get('auc', 0), 4),
                })

    if not rows:
        print("[警告] 没有模型结果可供对比")
        return None

    df = pd.DataFrame(rows)
    df = df.sort_values('F1分数', ascending=False).reset_index(drop=True)
    df.index = df.index + 1

    print("\n" + "=" * 75)
    print("                    模型性能综合对比")
    print("=" * 75)
    print(df.to_string())

    if save_path:
        df.to_csv(save_path, index=True, encoding='utf-8-sig')
        print(f"\n[OK] 对比结果已保存: {save_path}")

    return df


def plot_model_comparison(df, save_path=None):
    """绘制模型对比柱状图"""
    if df is None or df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = ['准确率', 'F1分数', 'AUC']
    colors = ['#4C78A8', '#F58518', '#54A24B']

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[i]
        bars = ax.bar(df['模型'], df[metric], color=color, alpha=0.8, edgecolor='black')
        ax.set_title(metric, fontsize=14)
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('中文情感分析模型性能对比', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] 模型对比图已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_comprehensive_comparison(df, save_path=None):
    """综合雷达图对比"""
    if df is None or df.empty:
        return

    metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC']
    n_models = len(df)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.Set2(np.linspace(0, 1, n_models))

    for idx, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in metrics] + [row[metrics[0]]]
        ax.plot(angles, values, 'o-', linewidth=2, label=row['模型'], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title('模型性能雷达图', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] 雷达图已保存: {save_path}")
    else:
        plt.show()
    plt.close()


# ==================== 混淆矩阵热图 ====================
def plot_confusion_matrices(results_dict, save_path=None):
    """
    绘制多个模型的混淆矩阵对比
    results_dict: {'模型名': {'y_true': [...], 'y_pred': [...]}}
    """
    n = len(results_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, results_dict.items()):
        cm = confusion_matrix(data['y_true'], data['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Neg', 'Pos'],
                    yticklabels=['Neg', 'Pos'], ax=ax)
        ax.set_title(f'{name}\nConfusion Matrix', fontsize=12)
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

    plt.suptitle('混淆矩阵对比', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] 混淆矩阵对比图已保存: {save_path}")
    else:
        plt.show()
    plt.close()


# ==================== 分析报告生成 ====================
def generate_analysis_report(df, save_path=None):
    """生成文本分析报告"""
    if df is None or df.empty:
        return

    best_model = df.iloc[0]
    worst_model = df.iloc[-1]

    report = f"""
================================================================================
                基于自然语言处理的中文情感分析系统 - 模型评估报告
================================================================================

一、概述
--------------------------------------------------------------------------------
本报告对中文情感分析系统中实现的多种模型进行了全面的性能评估。
数据集划分为训练集、验证集和测试集，评估指标包括准确率(Accuracy)、
精确率(Precision)、召回率(Recall)、F1分数和AUC-ROC。

二、评估指标说明
--------------------------------------------------------------------------------
• 准确率 (Accuracy): 预测正确的样本占总样本的比例
• 精确率 (Precision): 预测为正的样本中实际为正的比例
• 召回率 (Recall): 实际为正的样本中被正确预测为正的比例
• F1分数 (F1): 精确率和召回率的调和平均
• AUC-ROC: ROC曲线下面积，衡量模型区分能力

三、模型性能排名
--------------------------------------------------------------------------------
{df.to_string()}

四、最佳与最差模型
--------------------------------------------------------------------------------
  最佳模型: {best_model['模型']} ({best_model['类型']})
    - 准确率: {best_model['准确率']:.4f}
    - F1分数: {best_model['F1分数']:.4f}
    - AUC:   {best_model['AUC']:.4f}

  最差模型: {worst_model['模型']} ({worst_model['类型']})
    - 准确率: {worst_model['准确率']:.4f}
    - F1分数: {worst_model['F1分数']:.4f}
    - AUC:   {worst_model['AUC']:.4f}

五、各类模型分析
--------------------------------------------------------------------------------
【传统机器学习方法】
  代表模型: SVM + TF-IDF, Naive Bayes + TF-IDF
  优势:
    - 训练速度快，计算资源需求低
    - 模型简单，易于解释
    - 在小数据集上表现稳定
  劣势:
    - 难以捕获长距离语义依赖
    - 特征工程依赖人工设计
    - 对未登录词泛化能力差

【深度学习方法】
  代表模型: TextCNN, BiLSTM
  优势:
    - 自动学习文本特征表示
    - 能够捕获局部和全局语义信息
    - 对复杂文本模式有更强建模能力
  劣势:
    - 训练时间较长
    - 需要较多标注数据
    - 对计算资源有一定要求

【预训练语言模型】
  代表模型: BERT-base-Chinese
  优势:
    - 预训练+微调范式，效果最好
    - 深度双向语义理解
    - 强大的迁移学习能力
  劣势:
    - 模型体积大，推理速度慢
    - 计算资源需求高
    - 调参复杂

六、适用场景推荐
--------------------------------------------------------------------------------
  • 资源受限/边缘设备部署  -> 传统ML模型 (SVM/Naive Bayes)
  • 中等规模数据集          -> 深度学习模型 (TextCNN/LSTM)
  • 追求最高精度            -> BERT等预训练模型
  • 实时性要求高            -> TextCNN + TF-IDF特征
  • 冷启动/小样本           -> BERT微调

七、工程实践建议
--------------------------------------------------------------------------------
  1. 实际部署时可采用模型蒸馏或量化压缩BERT模型
  2. 多模型集成往往能获得更稳定的预测结果
  3. 线上A/B测试验证模型实际效果
  4. 定期用新数据对模型进行增量训练
  5. 建立反馈机制，持续优化模型

================================================================================
                              报告生成完毕
================================================================================
"""
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n[OK] 分析报告已保存: {save_path}")
    else:
        print(report)

    return report


# ==================== 主函数 ====================
if __name__ == '__main__':
    # 演示评估模块
    print("\n" + "=" * 60)
    print("Step 5: 模型评估与可视化")
    print("=" * 60)

    # 模拟对比数据
    demo_results = [
        {'model': 'SVM (TF-IDF)', 'accuracy': 0.892, 'precision': 0.895, 'recall': 0.889, 'f1': 0.892, 'auc': 0.955},
        {'model': 'Naive Bayes (TF-IDF)', 'accuracy': 0.871, 'precision': 0.865, 'recall': 0.878, 'f1': 0.871, 'auc': 0.939},
        {'model': 'Logistic Regression', 'accuracy': 0.885, 'precision': 0.882, 'recall': 0.890, 'f1': 0.886, 'auc': 0.950},
        {'model': 'Complement NB', 'accuracy': 0.869, 'precision': 0.870, 'recall': 0.867, 'f1': 0.868, 'auc': 0.937},
        {'model': 'TextCNN', 'accuracy': 0.903, 'precision': 0.908, 'recall': 0.897, 'f1': 0.902, 'auc': 0.964},
        {'model': 'BiLSTM', 'accuracy': 0.901, 'precision': 0.904, 'recall': 0.897, 'f1': 0.900, 'auc': 0.963},
        {'model': 'BERT-base-Chinese', 'accuracy': 0.928, 'precision': 0.931, 'recall': 0.925, 'f1': 0.928, 'auc': 0.980},
    ]

    df = compare_all_models(traditional_results=demo_results[:4],
                           deep_results=demo_results[4:6],
                           bert_results=[demo_results[6]],
                           save_path=os.path.join(EVAL_DIR, 'model_comparison.csv'))

    plot_model_comparison(df, save_path=os.path.join(EVAL_DIR, 'model_comparison_bar.png'))
    plot_comprehensive_comparison(df, save_path=os.path.join(EVAL_DIR, 'model_comparison_radar.png'))
    generate_analysis_report(df, save_path=os.path.join(EVAL_DIR, 'analysis_report.txt'))

    # 生成示例词云
    sample_positive = " ".join(["好 棒 赞 优秀 完美 喜欢 推荐 值得 漂亮 舒服"] * 100)
    sample_negative = " ".join(["差 烂 糟 失望 不满 糟糕 讨厌 后悔 垃圾 难看"] * 100)

    generate_wordcloud([sample_positive], label=1,
                       save_path=os.path.join(EVAL_DIR, 'wordcloud_positive.png'),
                       title='积极评论词云')
    generate_wordcloud([sample_negative], label=0,
                       save_path=os.path.join(EVAL_DIR, 'wordcloud_negative.png'),
                       title='消极评论词云')

    print(f"\n所有评估结果已保存至: {EVAL_DIR}")
