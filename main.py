"""
================================================================================
  基于自然语言处理的中文情感分析系统 - 主程序
  Chinese Sentiment Analysis System
================================================================================
  功能: 完整流水线 — 数据预处理 -> 传统ML -> 深度学习 -> BERT -> Web部署
  作者: 课程设计
  日期: 2026-05-26
================================================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE' # 允许程序重复加载 OpenMP 多线程库

import os
import sys
import time
import argparse

# ==================== 路径设置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # 基础工程根路径
PROJECT_DIR = BASE_DIR
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
EVAL_DIR = os.path.join(PROJECT_DIR, 'evaluation')

sys.path.insert(0, os.path.join(PROJECT_DIR, 'preprocessing'))
sys.path.insert(0, os.path.join(PROJECT_DIR, 'traditional_ml'))
sys.path.insert(0, os.path.join(PROJECT_DIR, 'deep_learning'))
sys.path.insert(0, os.path.join(PROJECT_DIR, 'evaluation'))
sys.path.insert(0, os.path.join(PROJECT_DIR, 'web'))

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


# ==================== 步骤1: 数据预处理 ====================
def step1_data_preprocessing():
    """Step 1: 数据预处理"""
    print("\n" + "=" * 65)
    print("  Step 1: 数据获取与预处理")
    print("=" * 65)

    # 执行步骤 1 时才导入预处理模块，只跑 Web / 只跑 BERT 时不用加载，减少内存占用；
    from preprocessing.text_preprocessing import (
        generate_stopwords_file, TextPreprocessor,
        split_data, load_sentiment_dataset
    )

    # 生成停用词文件，拼接停用词文件完整路径 data/stopwords/stopwords.txt
    stopwords_path = os.path.join(DATA_DIR, 'stopwords', 'stopwords.txt')
    generate_stopwords_file(stopwords_path)
    print(f"  [OK] 停用词表已生成: {stopwords_path}")

    # 加载真实数据集
    df, data_meta = load_sentiment_dataset(
        cache_dir=os.path.join(DATA_DIR, 'hf_cache')
    )
    print(f"  [OK] 数据集已加载: {data_meta['source']} ({len(df)} 条)")
    print(f"  数据源类型: {data_meta['type']}")

    print(f"  积极评论: {(df['label']==1).sum()} 条 | 消极评论: {(df['label']==0).sum()} 条")

    # 分词预处理
    # 文本清洗封装在 TextPreprocessor 的 clean_text 方法
    preprocessor = TextPreprocessor()
    print("  正在进行分词处理...")

    # 循环列表里每一条文本，
    # 依次执行clean_text()：清洗噪声（去掉标点、表情、特殊符号）
    # tokenize_and_filter()：jieba 分词 + 过滤停用词、过滤单字
    # 单词列表用空格拼接为字符串：
    df['text_processed'] = preprocessor.preprocess(df['text'].tolist())

    # 生成词表
    preprocessor.build_vocab(df['text_processed'].tolist(), min_freq=2)

    # 划分数据集
    train, val, test = split_data(df)
    print(f"  数据划分 -> 训练集: {len(train)} | 验证集: {len(val)} | 测试集: {len(test)}")

    # 保存预处理后的数据
    train.to_csv(os.path.join(DATA_DIR, 'train.csv'), index=False, encoding='utf-8')
    val.to_csv(os.path.join(DATA_DIR, 'val.csv'), index=False, encoding='utf-8')
    test.to_csv(os.path.join(DATA_DIR, 'test.csv'), index=False, encoding='utf-8')
    print(f"  [OK] 预处理后数据已保存")

    # 保存预处理器
    preprocessor.save(os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    print(f"  词汇表大小: {preprocessor.vocab_size}")

    print("\n  Step 1 完成!")
    return df, train, val, test, preprocessor

"""
流水线第二步，使用传统机器学习完成情感分类，
底层基于 TF-IDF 文本特征 + SVM / 朴素贝叶斯 / 逻辑回归等模型；
输入: Step1 输出的训练集、测试集、预处理器，
输出:各模型评估指标与汇总表格。
"""
# ==================== 步骤2: 传统ML模型 ====================
def step2_traditional_ml(train, test, preprocessor):
    """Step 2: 传统机器学习模型"""
    print("\n" + "=" * 65)
    print("  Step 2: 传统机器学习模型 (TF-IDF + SVM / NB / LR)")
    print("=" * 65)

    from traditional_ml.models import TraditionalMLModels

    ml_pipeline = TraditionalMLModels()

    # 训练并评估所有传统模型
    results, summary_df = ml_pipeline.train_and_evaluate(
        # 训练集分词文本列表，作为 TF-IDF 输入
        train['text_processed'].tolist(),
        # 测试集分词文本，仅用于评估
        test['text_processed'].tolist(),
        train['label'].values, # 训练集情感标签
        test['label'].values # 测试集真实标签
    )

    print("\n  Step 2 完成!")
    return results, summary_df


# ==================== 步骤3: 深度学习模型 ====================
def step3_deep_learning(train, val, test, preprocessor): # 存着全局词表
    """Step 3: 深度学习模型"""
    print("\n" + "=" * 65)
    print("  Step 3: 深度学习模型 (TextCNN / BiLSTM)")
    print("=" * 65)

    from deep_learning.models import train_deep_models

    results, trainer_cnn, trainer_lstm = train_deep_models(
        train['text_processed'].tolist(),
        val['text_processed'].tolist(),
        test['text_processed'].tolist(),
        train['label'].values,
        val['label'].values,
        test['label'].values,
        preprocessor.vocab, # 全局词表
        max_len=100
    )

    print("\n  Step 3 完成!")
    return results


# ==================== 步骤4: BERT模型 ====================
def step4_bert(train, val, test):
    """Step 4: BERT微调模型"""
    print("\n" + "=" * 65)
    print("  Step 4: BERT微调模型 (bert-base-chinese)")
    print("=" * 65)
    print("  提示: BERT训练需要GPU，首次运行会下载模型（约400MB）")
    print("  训练时间取决于硬件配置（GPU约5-15分钟，CPU可能更长）")
    print("-" * 65)

    bert_path = os.path.join(MODELS_DIR, 'bert_sentiment')

    try:
        from deep_learning.bert_model import BertTrainer, evaluate_saved_bert
        from sklearn.metrics import precision_score, recall_score
    except ImportError as e:
        print(f"  [警告] BERT模块导入失败: {e}")
        print("  [提示] 请确保已安装: pip install transformers")
        return None

    if os.path.isdir(bert_path):
        print("  [OK] 检测到已保存的BERT模型，直接进行测试集评估...")
        metrics = evaluate_saved_bert(
            bert_path,
            test['text'].tolist(),
            test['label'].values,
            batch_size=32,
            max_len=128
        )
        results = [{
            'model': 'BERT-base-Chinese',
            'accuracy': round(metrics['acc'], 4),
            'precision': round(metrics['precision'], 4),
            'recall': round(metrics['recall'], 4),
            'f1': round(metrics['f1'], 4),
            'auc': round(metrics['auc'], 4),
        }]
        import pandas as pd
        pd.DataFrame(results).to_csv(os.path.join(MODELS_DIR, 'bert_results.csv'), index=False)
        try:
            from deep_learning.bert_model import plot_bert_confusion_matrix
            plot_bert_confusion_matrix(
                metrics['labels'],
                metrics['preds'],
                os.path.join(MODELS_DIR, 'bert_cm.png')
            )
        except Exception:
            pass
        print(f"\n  BERT测试集 F1: {metrics['f1']:.4f} | Acc: {metrics['acc']:.4f}")
        print("\n  Step 4 完成!")
        return results

    # 参数设置（可调整）
    BERT_EPOCHS = 2  # 演示用，正式训练建议3-5
    BERT_BATCH_SIZE = 16

    trainer = BertTrainer(
        model_name='bert-base-chinese',
        lr=2e-5,
        epochs=BERT_EPOCHS,
        batch_size=BERT_BATCH_SIZE,
        max_len=128
    )

    trainer.prepare_data(
        train['text'].tolist(), train['label'].values,
        val['text'].tolist(), val['label'].values
    )

    history, final_metrics = trainer.fit()

    # 保存模型
    trainer.save(bert_path)

    # 绘制训练曲线
    try:
        from deep_learning.bert_model import plot_bert_training_curve, plot_bert_confusion_matrix
        plot_bert_training_curve(history,
            os.path.join(MODELS_DIR, 'bert_training_curve.png'))
        plot_bert_confusion_matrix(
            final_metrics['labels'],
            final_metrics['preds'],
            os.path.join(MODELS_DIR, 'bert_cm.png')
        )
    except Exception:
        pass

    import pandas as pd
    results = [{
        'model': 'BERT-base-Chinese',
        'accuracy': round(final_metrics['acc'], 4),
        'precision': round(precision_score(final_metrics['labels'], final_metrics['preds']), 4),
        'recall': round(recall_score(final_metrics['labels'], final_metrics['preds']), 4),
        'f1': round(final_metrics['f1'], 4),
        'auc': round(final_metrics['auc'], 4),
    }]
    pd.DataFrame(results).to_csv(os.path.join(MODELS_DIR, 'bert_results.csv'), index=False)

    print(f"\n  BERT验证集 F1: {final_metrics['f1']:.4f} | Acc: {final_metrics['acc']:.4f}")
    print("\n  Step 4 完成!")
    return results


# ==================== 步骤5: 模型对比 ====================
def step5_evaluation(traditional_results, deep_results, bert_results):
    """Step 5: 模型性能对比与可视化"""
    print("\n" + "=" * 65)
    print("  Step 5: 模型性能对比与可视化")
    print("=" * 65)

    import importlib.util

    eval_path = os.path.join(EVAL_DIR, 'evaluation.py')
    spec = importlib.util.spec_from_file_location('evaluation_module', eval_path)
    eval_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_module)

    # 综合对比
    df = eval_module.compare_all_models(
        traditional_results=traditional_results,
        deep_results=deep_results,
        bert_results=bert_results,
        save_path=os.path.join(EVAL_DIR, 'model_comparison.csv')
    )

    # 绘制对比图
    eval_module.plot_model_comparison(df,
        save_path=os.path.join(EVAL_DIR, 'model_comparison_bar.png'))
    eval_module.plot_comprehensive_comparison(df,
        save_path=os.path.join(EVAL_DIR, 'model_comparison_radar.png'))

    # 生成分析报告
    eval_module.generate_analysis_report(df,
        save_path=os.path.join(EVAL_DIR, 'analysis_report.txt'))

    print("\n  Step 5 完成!")
    return df


# ==================== 步骤6: Web服务 ====================
def step6_web_service():
    """Step 6: 启动Web服务"""
    print("\n" + "=" * 65)
    print("  Step 6: 启动Web服务")
    print("=" * 65)
    print("  访问地址: http://127.0.0.1:5000")
    print("  按 Ctrl+C 停止服务")
    print("=" * 65 + "\n")

    from web.app import app, load_models

    load_models()
    app.run(host='127.0.0.1', port=5000, debug=False)


# ==================== 演示预测 ====================
def demo_prediction(preprocessor):
    """演示预测功能"""
    print("\n" + "=" * 65)
    print("  演示: 单条文本情感预测")
    print("=" * 65)

    from preprocessing.text_preprocessing import clean_text, tokenize_and_filter

    demo_texts = [
        "这家酒店的服务非常好，环境干净整洁，下次还会再来！",
        "太差了，产品质量堪忧，完全不值这个价格，强烈不推荐！",
        "还行吧，一般般，没有什么特别的感觉，中规中矩。",
    ]

    try:
        for text in demo_texts:
            clean = clean_text(text)
            words = tokenize_and_filter(clean, preprocessor.stopwords)
            print(f"\n  原文: {text}")
            print(f"  分词: {' / '.join(words[:15])}...")
    except Exception as e:
        print(f"  [提示] 预测演示需要先完成模型训练")


# ==================== 帮助信息 ====================
def print_help():
    help_text = """
================================================================================
  基于自然语言处理的中文情感分析系统 - 使用帮助
================================================================================

【运行完整流程】
  python main.py --all

【分步运行】
  python main.py --step 1          # Step 1: 数据预处理
  python main.py --step 2          # Step 2: 传统ML模型
  python main.py --step 3          # Step 3: 深度学习模型
  python main.py --step 4          # Step 4: BERT模型（需要GPU）
  python main.py --step 5          # Step 5: 模型评估对比
  python main.py --web             # Step 6: 启动Web服务

【其他选项】
  python main.py --demo            # 演示预测
  python main.py --skip-bert       # 跳过BERT训练（节省时间）

【Web服务】
  启动服务后访问: http://127.0.0.1:5000
  支持文本输入、模型选择、批量预测

【输出目录】
  data/          - 数据集和预处理结果
  models/        - 训练好的模型文件
  evaluation/    - 评估报告、可视化图表

================================================================================
"""
    print(help_text)


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(description='中文情感分析系统')
    parser.add_argument('--all', action='store_true', help='运行完整流程')
    parser.add_argument('--step', type=int, choices=[1, 2, 3, 4, 5], help='运行指定步骤')
    parser.add_argument('--web', action='store_true', help='启动Web服务')
    parser.add_argument('--demo', action='store_true', help='演示预测')
    parser.add_argument('--skip-bert', action='store_true', help='跳过BERT训练')
    parser.add_argument('--help-cmd', action='store_true', help='显示帮助')
    args = parser.parse_args()

    if args.help_cmd or len(sys.argv) == 1:
        print_help()
        return

    # 打印标题
    print("\n" + "=" * 65)
    print("  基于自然语言处理的中文情感分析系统")
    print("  Chinese Sentiment Analysis System")
    print("=" * 65)
    print(f"  工作目录: {PROJECT_DIR}")
    print(f"  PyTorch设备: cuda" if False else f"  PyTorch设备: CPU/自动检测")
    print("=" * 65)

    # 完整流程
    if args.all:
        start = time.time()

        # Step 1
        df, train, val, test, preprocessor = step1_data_preprocessing()

        # Step 2
        traditional_results, _ = step2_traditional_ml(train, test, preprocessor)

        # Step 3
        deep_results = step3_deep_learning(train, val, test, preprocessor)

        # Step 4
        bert_results = None
        if not args.skip_bert:
            bert_results = step4_bert(train, val, test)
        else:
            print("\n  [跳过] BERT训练（使用 --skip-bert 参数）")

        # Step 5
        step5_evaluation(traditional_results, deep_results, bert_results)

        # 演示
        demo_prediction(preprocessor)

        elapsed = time.time() - start
        print(f"\n{'=' * 65}")
        print(f"  全部流程完成！耗时: {elapsed/60:.1f} 分钟")
        print(f"  模型文件位于: {MODELS_DIR}")
        print(f"  评估报告位于: {EVAL_DIR}")
        print(f"  启动Web服务: python main.py --web")
        print(f"{'=' * 65}\n")
        return

    # 单步执行
    if args.step == 1:
        df, train, val, test, preprocessor = step1_data_preprocessing()
        return

    if args.step in [2, 3, 4, 5]:
        import pandas as pd
        try:
            train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
            val = pd.read_csv(os.path.join(DATA_DIR, 'val.csv'))
            test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
        except FileNotFoundError:
            print("[错误] 请先运行 Step 1 生成数据: python main.py --step 1")
            return

        from preprocessing.text_preprocessing import TextPreprocessor, load_stopwords, tokenize_and_filter
        preprocessor = TextPreprocessor()
        preprocessor.stopwords = load_stopwords()
        df = pd.concat([train, val, test], ignore_index=True)
        df['text_processed'] = preprocessor.preprocess(df['text'].tolist())
        preprocessor.build_vocab(df['text_processed'].tolist(), min_freq=2)
        train['text_processed'] = preprocessor.preprocess(train['text'].tolist())
        val['text_processed'] = preprocessor.preprocess(val['text'].tolist())
        test['text_processed'] = preprocessor.preprocess(test['text'].tolist())

    if args.step == 2:
        traditional_results, _ = step2_traditional_ml(train, test, preprocessor)
        return

    if args.step == 3:
        deep_results = step3_deep_learning(train, val, test, preprocessor)
        return

    if args.step == 4:
        bert_results = step4_bert(train, val, test)
        return

    if args.step == 5:
        import pandas as pd
        # 加载所有结果
        traditional_path = os.path.join(MODELS_DIR, 'traditional_ml_results.csv')
        deep_path = os.path.join(MODELS_DIR, 'deep_learning_results.csv')
        bert_path = os.path.join(MODELS_DIR, 'bert_results.csv')

        trad_df = pd.read_csv(traditional_path) if os.path.exists(traditional_path) else None
        deep_df = pd.read_csv(deep_path) if os.path.exists(deep_path) else None
        bert_df = pd.read_csv(bert_path) if os.path.exists(bert_path) else None

        trad_results = trad_df.to_dict('records') if trad_df is not None else None
        deep_results = deep_df.to_dict('records') if deep_df is not None else None
        bert_results = bert_df.to_dict('records') if bert_df is not None else None

        step5_evaluation(trad_results, deep_results, bert_results)
        return

    if args.web:
        step6_web_service()
        return

    if args.demo:
        from preprocessing.text_preprocessing import TextPreprocessor, load_stopwords
        preprocessor = TextPreprocessor()
        preprocessor.stopwords = load_stopwords()
        demo_prediction(preprocessor)
        return

    print_help()


if __name__ == '__main__':
    main()
