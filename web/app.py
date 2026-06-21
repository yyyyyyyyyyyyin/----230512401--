"""
Web 服务模块 - Flask REST API + 前端页面
支持单条预测、批量分析、对象级评论分析。
"""
import os
import io
import base64
import pickle
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
PREPROCESS_DIR = os.path.join(PROJECT_DIR, 'preprocessing')
EVAL_DIR = os.path.join(PROJECT_DIR, 'evaluation')
DEMO_DIR = os.path.join(PROJECT_DIR, 'demo_upload_files')

import sys
sys.path.insert(0, PREPROCESS_DIR)

# ==================== Flask 应用 ====================
app = Flask(__name__)
CORS(app)

# ==================== 全局变量 ====================
textcnn_model = None
bilstm_model = None
tfidf_vectorizer = None
svm_model = None
bert_predictor = None
preprocessor = None
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEXT_COLUMN_CANDIDATES = ['text', 'review', 'comment', 'content', 'sentence', 'reviews']
LABEL_COLUMN_CANDIDATES = ['label', 'labels', 'sentiment', 'polarity']


def load_models():
    """加载已训练模型。"""
    global textcnn_model, bilstm_model, tfidf_vectorizer, svm_model, bert_predictor, preprocessor

    print("[INFO] 正在加载模型...")

    try:
        import text_preprocessing
        preprocessor = text_preprocessing.TextPreprocessor()
        preprocessor_path = os.path.join(MODELS_DIR, 'preprocessor.pkl')
        if os.path.exists(preprocessor_path):
            preprocessor.load(preprocessor_path)
        else:
            preprocessor.stopwords = text_preprocessing.load_stopwords()
        print("[OK] 预处理器加载完成")
    except Exception as e:
        print(f"[WARN] 预处理器加载失败: {e}")

    try:
        svm_path = os.path.join(MODELS_DIR, 'SVM_(TF-IDF).pkl')
        tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
        if os.path.exists(svm_path):
            with open(svm_path, 'rb') as f:
                svm_data = pickle.load(f)
            svm_model = svm_data.get('model')
            print("[OK] SVM 模型加载完成")
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'rb') as f:
                tfidf_data = pickle.load(f)
            tfidf_vectorizer = tfidf_data.get('tfidf')
    except Exception as e:
        print(f"[WARN] 传统模型加载失败: {e}")

    try:
        class TextCNN(nn.Module):
            def __init__(self, vocab_size, embed_dim=128, num_filters=128,
                         filter_sizes=(2, 3, 4, 5), dropout=0.5, num_classes=1):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.convs = nn.ModuleList([
                    nn.Conv1d(embed_dim, num_filters, fs, padding=fs // 2)
                    for fs in filter_sizes
                ])
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

            def forward(self, x):
                x = self.embedding(x)
                x = x.permute(0, 2, 1)
                conv_outputs = []
                for conv in self.convs:
                    c = F.relu(conv(x))
                    c = F.max_pool1d(c, c.size(2)).squeeze(2)
                    conv_outputs.append(c)
                x = torch.cat(conv_outputs, dim=1)
                x = self.dropout(x)
                return self.fc(x).squeeze(1)

        textcnn_path = os.path.join(MODELS_DIR, 'textcnn.pt')
        if os.path.exists(textcnn_path) and preprocessor is not None:
            vocab_size = len(preprocessor.vocab)
            textcnn_model = TextCNN(vocab_size)
            checkpoint = torch.load(textcnn_path, map_location=DEVICE, weights_only=False)
            textcnn_model.load_state_dict(checkpoint['model_state'])
            textcnn_model.to(DEVICE)
            textcnn_model.eval()
            print("[OK] TextCNN 模型加载完成")
    except Exception as e:
        print(f"[WARN] TextCNN 模型加载失败: {e}")

    try:
        class BiLSTM(nn.Module):
            def __init__(self, vocab_size, embed_dim=128, hidden_dim=128,
                         num_layers=2, dropout=0.5, num_classes=1, bidirectional=True):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(
                    embed_dim, hidden_dim, num_layers=num_layers,
                    batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers > 1 else 0
                )
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, num_classes)

            def forward(self, x):
                x = self.embedding(x)
                _, (hidden, _) = self.lstm(x)
                if self.lstm.bidirectional:
                    hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
                else:
                    hidden = hidden[-1]
                return self.fc(self.dropout(hidden)).squeeze(1)

        bilstm_path = os.path.join(MODELS_DIR, 'bilstm.pt')
        if os.path.exists(bilstm_path) and preprocessor is not None:
            vocab_size = len(preprocessor.vocab)
            bilstm_model = BiLSTM(vocab_size)
            checkpoint = torch.load(bilstm_path, map_location=DEVICE, weights_only=False)
            bilstm_model.load_state_dict(checkpoint['model_state'])
            bilstm_model.to(DEVICE)
            bilstm_model.eval()
            print("[OK] BiLSTM 模型加载完成")
    except Exception as e:
        print(f"[WARN] BiLSTM 模型加载失败: {e}")

    try:
        bert_path = os.path.join(MODELS_DIR, 'bert_sentiment')
        if os.path.isdir(bert_path):
            from deep_learning.bert_model import BertSentimentPredictor
            bert_predictor = BertSentimentPredictor(model_path=bert_path)
            print("[OK] BERT 模型加载完成")
    except Exception as e:
        print(f"[WARN] BERT 模型加载失败: {e}")

    print(f"[INFO] 模型加载完成，当前设备: {DEVICE}")


def _prepare_text(text):
    import text_preprocessing
    clean_text_str = text_preprocessing.clean_text(text)
    words = text_preprocessing.tokenize_and_filter(clean_text_str, preprocessor.stopwords)
    return clean_text_str, words


def predict_svm(text):
    if svm_model is None or tfidf_vectorizer is None or preprocessor is None:
        return None, None, "SVM 模型未加载"
    try:
        _, words = _prepare_text(text)
        processed_text = ' '.join(words)
        x = tfidf_vectorizer.transform([processed_text])
        pred = svm_model.predict(x)[0]
        if hasattr(svm_model, 'predict_proba'):
            prob = svm_model.predict_proba(x)[0][1]
        elif hasattr(svm_model, 'decision_function'):
            score = float(svm_model.decision_function(x)[0])
            prob = 1.0 / (1.0 + np.exp(-score))
        else:
            prob = float(pred)
        return int(pred), float(prob), None
    except Exception as e:
        return None, None, str(e)


def predict_textcnn(text):
    if textcnn_model is None or preprocessor is None:
        return None, None, "TextCNN 模型未加载"
    try:
        _, words = _prepare_text(text)
        seq = preprocessor.text_to_sequence(words)
        seq = preprocessor.pad_sequence(seq, max_len=100)
        tensor = torch.tensor([seq], dtype=torch.long).to(DEVICE)
        with torch.no_grad():
            logits = textcnn_model(tensor)
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob > 0.5 else 0
        return pred, float(prob), None
    except Exception as e:
        return None, None, str(e)


def predict_bilstm(text):
    if bilstm_model is None or preprocessor is None:
        return None, None, "BiLSTM 模型未加载"
    try:
        _, words = _prepare_text(text)
        seq = preprocessor.text_to_sequence(words)
        seq = preprocessor.pad_sequence(seq, max_len=100)
        tensor = torch.tensor([seq], dtype=torch.long).to(DEVICE)
        with torch.no_grad():
            logits = bilstm_model(tensor)
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob > 0.5 else 0
        return pred, float(prob), None
    except Exception as e:
        return None, None, str(e)


def predict_bert(text):
    if bert_predictor is None:
        return None, None, "BERT 模型未加载"
    try:
        result = bert_predictor.predict(text)
        return int(result['label_id']), float(result['probabilities']['积极']), None
    except Exception as e:
        return None, None, str(e)


def predict_all_models(text, model_type='all'):
    """返回指定模型或集成模型的详细预测结果。"""
    model_results = []

    if model_type in ['all', 'svm']:
        pred, prob, _ = predict_svm(text)
        if pred is not None:
            model_results.append({
                'model': 'SVM (TF-IDF)',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'textcnn']:
        pred, prob, _ = predict_textcnn(text)
        if pred is not None:
            model_results.append({
                'model': 'TextCNN',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'bilstm']:
        pred, prob, _ = predict_bilstm(text)
        if pred is not None:
            model_results.append({
                'model': 'BiLSTM',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'bert']:
        pred, prob, _ = predict_bert(text)
        if pred is not None:
            model_results.append({
                'model': 'BERT',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if not model_results:
        return None

    if model_type == 'all':
        avg_prob = float(np.mean([r['prob'] for r in model_results]))
        pred = 1 if avg_prob > 0.5 else 0
        label = '积极' if pred == 1 else '消极'
        confidence = max(avg_prob, 1 - avg_prob)
        return {
            'label': label,
            'confidence': round(float(confidence), 4),
            'model_used': '集成预测',
            'model_results': model_results,
            'probability_positive': round(avg_prob, 4)
        }

    result = model_results[0]
    return {
        'label': result['label'],
        'confidence': round(float(max(result['prob'], 1 - result['prob'])), 4),
        'model_used': result['model'],
        'model_results': model_results,
        'probability_positive': round(float(result['prob']), 4)
    }


def summarize_batch(results):
    total = len(results)
    if total == 0:
        return {
            'total': 0,
            'positive': 0,
            'negative': 0,
            'positive_ratio': 0.0,
            'negative_ratio': 0.0,
            'avg_confidence': 0.0,
            'score': 0.0
        }

    positive = sum(1 for r in results if r['label'] == '积极')
    negative = total - positive
    avg_confidence = float(np.mean([r['confidence'] for r in results]))
    positive_ratio = positive / total
    negative_ratio = negative / total
    return {
        'total': total,
        'positive': positive,
        'negative': negative,
        'positive_ratio': round(positive_ratio, 4),
        'negative_ratio': round(negative_ratio, 4),
        'avg_confidence': round(avg_confidence, 4),
        'score': round(positive_ratio * 100, 2)
    }


def split_reviews_from_text_blob(raw_text):
    """将文本块解析为评论列表。

    规则：
    - 如果存在空行，则空行视为评论分隔符，单个评论内部允许换行
    - 如果不存在空行，则按单行拆分，兼容旧用法
    """
    normalized = str(raw_text or '').replace('\r\n', '\n').replace('\r', '\n').strip()
    if not normalized:
        return []

    if re.search(r'\n\s*\n', normalized):
        blocks = re.split(r'\n\s*\n+', normalized)
        texts = [' '.join(line.strip() for line in block.split('\n') if line.strip()) for block in blocks]
    else:
        texts = [line.strip() for line in normalized.split('\n')]

    return [text for text in texts if text]


def _read_text_file(file_storage):
    raw_bytes = file_storage.read()
    file_storage.stream.seek(0)
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk'):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError('无法识别文本文件编码，请使用 UTF-8、GBK 或 GB18030 编码。')


def _extract_texts_from_dataframe(df):
    if df is None or df.empty:
        return []

    lower_map = {str(col).strip().lower(): col for col in df.columns}
    text_col = None
    for name in TEXT_COLUMN_CANDIDATES:
        if name in lower_map:
            text_col = lower_map[name]
            break

    if text_col is None:
        object_cols = [col for col in df.columns if df[col].dtype == object]
        if len(df.columns) == 1:
            text_col = df.columns[0]
        elif object_cols:
            text_col = object_cols[0]

    if text_col is None:
        return []

    texts = []
    for value in df[text_col].tolist():
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            texts.append(text)
    return texts


def _read_csv_with_fallback(file_storage):
    raw_bytes = file_storage.read()
    file_storage.stream.seek(0)
    last_error = None

    for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk'):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if not df.empty:
                return df
        except Exception as exc:
            last_error = exc

    for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk'):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, header=None, names=['text'])
            if not df.empty:
                return df
        except Exception as exc:
            last_error = exc

    raise ValueError(f'CSV 文件读取失败: {last_error}')


def parse_uploaded_reviews(file_storage):
    if file_storage is None or not file_storage.filename:
        raise ValueError('未接收到上传文件。')

    filename = file_storage.filename
    ext = os.path.splitext(filename)[1].lower()

    if ext == '.txt':
        content = _read_text_file(file_storage)
        texts = split_reviews_from_text_blob(content)
    elif ext == '.csv':
        df = _read_csv_with_fallback(file_storage)
        texts = _extract_texts_from_dataframe(df)
    elif ext in {'.xls', '.xlsx'}:
        try:
            engine = 'xlrd' if ext == '.xls' else 'openpyxl'
            df = pd.read_excel(file_storage, engine=engine)
        except ImportError as exc:
            raise ValueError('读取 Excel 需要安装 openpyxl 或 xlrd 依赖。') from exc
        texts = _extract_texts_from_dataframe(df)
    else:
        raise ValueError('仅支持 .txt、.csv、.xls、.xlsx 文件。')

    cleaned_texts = [text for text in texts if str(text).strip()]
    if not cleaned_texts:
        raise ValueError('文件中没有识别到可用评论，请检查文本列是否为 text/review/comment/content。')

    object_name = os.path.splitext(os.path.basename(filename))[0]
    return cleaned_texts[:100], object_name


def load_csv_records(path):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    return df.to_dict('records')


def load_dataset_summary():
    summary = {
        'total': 0,
        'train': 0,
        'val': 0,
        'test': 0,
        'train_labels': {},
        'val_labels': {},
        'test_labels': {},
    }
    split_files = {
        'train': os.path.join(DATA_DIR, 'train.csv'),
        'val': os.path.join(DATA_DIR, 'val.csv'),
        'test': os.path.join(DATA_DIR, 'test.csv'),
    }

    for split_name, path in split_files.items():
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        summary[split_name] = int(len(df))
        if 'label' in df.columns:
            summary[f'{split_name}_labels'] = {
                str(label): int(count) for label, count in df['label'].value_counts().sort_index().items()
            }

    summary['total'] = summary['train'] + summary['val'] + summary['test']
    return summary


def load_showcase_payload():
    comparison = load_csv_records(os.path.join(EVAL_DIR, 'model_comparison.csv'))
    traditional = load_csv_records(os.path.join(MODELS_DIR, 'traditional_ml_results.csv'))
    deep = load_csv_records(os.path.join(MODELS_DIR, 'deep_learning_results.csv'))
    bert = load_csv_records(os.path.join(MODELS_DIR, 'bert_results.csv'))
    dataset = load_dataset_summary()

    tasks = [
        {
            'name': '文本预处理',
            'progress': 100 if dataset['train'] and os.path.exists(os.path.join(MODELS_DIR, 'preprocessor.pkl')) else 0,
            'summary': '完成真实数据加载、清洗、分词、停用词过滤、词表构建和数据集切分。',
            'evidence': 'preprocessing/text_preprocessing.py, data/train.csv, models/preprocessor.pkl',
        },
        {
            'name': '传统机器学习',
            'progress': 100 if traditional else 0,
            'summary': '实现 TF-IDF + SVM / 朴素贝叶斯 / 逻辑回归，并输出混淆矩阵和 ROC 图。',
            'evidence': 'traditional_ml/models.py, models/traditional_ml_results.csv',
        },
        {
            'name': '深度学习模型',
            'progress': 100 if deep else 0,
            'summary': '实现 TextCNN 与 BiLSTM，使用统一训练器完成训练、早停和结果保存。',
            'evidence': 'deep_learning/models.py, models/deep_learning_results.csv',
        },
        {
            'name': 'BERT 微调',
            'progress': 100 if bert else 0,
            'summary': '接入 bert-base-chinese，支持本地模型优先、微调训练与已保存模型评估。',
            'evidence': 'deep_learning/bert_model.py, models/bert_sentiment/',
        },
        {
            'name': '评估可视化',
            'progress': 100 if comparison else 0,
            'summary': '汇总所有模型结果，输出柱状图、雷达图、词云和文本分析报告。',
            'evidence': 'evaluation/evaluation.py, evaluation/model_comparison.csv',
        },
        {
            'name': 'Web 部署',
            'progress': 100 if os.path.exists(os.path.join(BASE_DIR, 'app.py')) else 0,
            'summary': '实现单条预测、批量分析、对象综合分析、文件上传和成果展示页面。',
            'evidence': 'web/app.py, /api/predict, /api/batch_predict, /api/object_analyze',
        },
    ]

    assets = [
        {'label': '模型对比柱状图', 'url': '/assets/evaluation/model_comparison_bar.png'},
        {'label': '模型雷达图', 'url': '/assets/evaluation/model_comparison_radar.png'},
        {'label': '积极词云', 'url': '/assets/evaluation/wordcloud_positive.png'},
        {'label': '消极词云', 'url': '/assets/evaluation/wordcloud_negative.png'},
        {'label': 'TextCNN 训练曲线', 'url': '/assets/models/textcnn_training_curve.png'},
        {'label': 'BiLSTM 训练曲线', 'url': '/assets/models/bilstm_training_curve.png'},
        {'label': 'BERT 训练曲线', 'url': '/assets/models/bert_training_curve.png'},
    ]

    demo_files = []
    if os.path.isdir(DEMO_DIR):
        for name in sorted(os.listdir(DEMO_DIR)):
            path = os.path.join(DEMO_DIR, name)
            if os.path.isfile(path):
                demo_files.append({
                    'name': name,
                    'size_kb': round(os.path.getsize(path) / 1024, 1),
                    'url': f'/assets/demo/{name}',
                })
            else:
                for child in sorted(os.listdir(path)):
                    child_path = os.path.join(path, child)
                    if os.path.isfile(child_path):
                        demo_files.append({
                            'name': f'{name}/{child}',
                            'size_kb': round(os.path.getsize(child_path) / 1024, 1),
                            'url': f'/assets/demo/{name}/{child}',
                        })

    completion = round(sum(task['progress'] for task in tasks) / max(len(tasks), 1), 1)
    return {
        'dataset': dataset,
        'comparison': comparison,
        'traditional': traditional,
        'deep': deep,
        'bert': bert,
        'tasks': tasks,
        'assets': assets,
        'demo_files': demo_files,
        'completion': completion,
        'highlights': [
            '统一主流程入口，支持分步训练与一键运行。',
            'Web 端支持单条、批量、对象级三种展示模式。',
            '现已支持 TXT / CSV / Excel 拖拽或按钮上传。',
            '展示页可直接用于答辩录屏，串联指标、图表和功能完成度。',
        ],
    }


def build_top_terms(texts, label_value):
    from collections import Counter
    import text_preprocessing

    counter = Counter()
    for text in texts:
        words = text_preprocessing.tokenize_and_filter(text_preprocessing.clean_text(text), preprocessor.stopwords)
        counter.update(words)
    return [{'word': word, 'count': count} for word, count in counter.most_common(20)]


def build_wordcloud_base64(texts, color='Blues'):
    if not texts:
        return None

    from wordcloud import WordCloud
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    font_path = None
    possible_fonts = [
        'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/msyh.ttc',
        'C:/Windows/Fonts/simsun.ttc',
    ]
    for fp in possible_fonts:
        if os.path.exists(fp):
            font_path = fp
            break

    text = ' '.join(texts).strip()
    if not text:
        return None

    wc = WordCloud(
        width=900,
        height=420,
        background_color='white',
        font_path=font_path,
        max_words=160,
        random_state=42,
        collocations=False,
        colormap=color
    )
    wc.generate(text)

    fig = plt.figure(figsize=(10, 4.6))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


HTML_TEMPLATE = r'''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>中文情感分析工作台</title>
    <style>
        :root {
            --bg: #f3efe6;
            --panel: rgba(255, 252, 246, 0.88);
            --panel-strong: #fffaf1;
            --ink: #1f2a37;
            --muted: #5d6b7a;
            --accent: #b85c38;
            --accent-deep: #8f3f21;
            --accent-soft: #efc7a6;
            --teal: #0f766e;
            --rose: #b42318;
            --line: rgba(102, 91, 71, 0.16);
            --shadow: 0 24px 60px rgba(76, 47, 24, 0.14);
        }

        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
            color: var(--ink);
            background:
                radial-gradient(circle at top left, rgba(239, 199, 166, 0.65), transparent 35%),
                radial-gradient(circle at top right, rgba(184, 92, 56, 0.12), transparent 28%),
                linear-gradient(180deg, #f8f1e7 0%, #efe6da 100%);
            min-height: 100vh;
        }

        .shell {
            max-width: 1320px;
            margin: 0 auto;
            padding: 28px 20px 44px;
        }

        .hero {
            background: linear-gradient(135deg, rgba(255,250,241,0.95), rgba(247,235,220,0.92));
            border: 1px solid rgba(184,92,56,0.12);
            border-radius: 28px;
            box-shadow: var(--shadow);
            padding: 28px 28px 22px;
            position: relative;
            overflow: hidden;
        }

        .hero::after {
            content: "";
            position: absolute;
            right: -48px;
            top: -42px;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(184,92,56,0.18), transparent 68%);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            border-radius: 999px;
            background: rgba(184, 92, 56, 0.08);
            color: var(--accent-deep);
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.04em;
        }

        .hero h1 {
            margin: 16px 0 10px;
            font-size: 42px;
            line-height: 1.1;
            letter-spacing: -0.03em;
        }

        .hero p {
            margin: 0;
            color: var(--muted);
            max-width: 760px;
            font-size: 15px;
            line-height: 1.7;
        }

        .overview {
            margin-top: 24px;
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
        }

        .overview-card {
            background: rgba(255,255,255,0.62);
            border: 1px solid var(--line);
            border-radius: 20px;
            padding: 18px;
            min-height: 108px;
            backdrop-filter: blur(8px);
        }

        .overview-card .label {
            font-size: 12px;
            color: var(--muted);
            margin-bottom: 10px;
        }

        .overview-card .value {
            font-size: 28px;
            font-weight: 800;
            color: var(--ink);
        }

        .overview-card .sub {
            font-size: 13px;
            color: var(--muted);
            margin-top: 8px;
        }

        .workspace {
            margin-top: 22px;
            display: grid;
            grid-template-columns: 340px minmax(0, 1fr);
            gap: 20px;
        }

        .panel {
            background: var(--panel);
            border: 1px solid rgba(93,107,122,0.12);
            border-radius: 24px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
        }

        .sidebar {
            padding: 18px;
            position: sticky;
            top: 18px;
            height: fit-content;
        }

        .nav-title {
            font-size: 13px;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 12px;
        }

        .tab-list {
            display: grid;
            gap: 10px;
        }

        .tab-btn {
            text-align: left;
            border: 1px solid transparent;
            background: rgba(255,255,255,0.66);
            color: var(--ink);
            border-radius: 18px;
            padding: 14px 16px;
            cursor: pointer;
            transition: 180ms ease;
        }

        .tab-btn strong {
            display: block;
            font-size: 16px;
            margin-bottom: 4px;
        }

        .tab-btn span {
            font-size: 13px;
            color: var(--muted);
            line-height: 1.5;
        }

        .tab-btn.active {
            background: linear-gradient(135deg, rgba(184,92,56,0.14), rgba(239,199,166,0.3));
            border-color: rgba(184,92,56,0.22);
            transform: translateX(4px);
        }

        .sidebar-note {
            margin-top: 18px;
            padding: 16px;
            border-radius: 18px;
            background: #f6f0e8;
            border: 1px dashed rgba(184,92,56,0.3);
            font-size: 13px;
            color: var(--muted);
            line-height: 1.7;
        }

        .content {
            padding: 22px;
        }

        .tab-panel { display: none; }
        .tab-panel.active { display: block; animation: rise 220ms ease; }

        @keyframes rise {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .section-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 12px;
            margin-bottom: 18px;
        }

        .section-head h2 {
            margin: 0;
            font-size: 28px;
            letter-spacing: -0.02em;
        }

        .section-head p {
            margin: 4px 0 0;
            color: var(--muted);
            font-size: 14px;
            line-height: 1.6;
        }

        .card-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 18px;
        }

        .card {
            background: var(--panel-strong);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 18px;
        }

        .card.wide {
            grid-column: 1 / -1;
        }

        .field {
            margin-bottom: 16px;
        }

        .field:last-child { margin-bottom: 0; }

        .field label {
            display: block;
            margin-bottom: 8px;
            font-size: 13px;
            color: var(--muted);
            font-weight: 700;
        }

        textarea, select, input[type="text"] {
            width: 100%;
            border: 1px solid rgba(93,107,122,0.2);
            background: #fffdf9;
            color: var(--ink);
            border-radius: 16px;
            padding: 14px 16px;
            font: inherit;
            line-height: 1.6;
            transition: 160ms ease;
        }

        textarea {
            min-height: 150px;
            resize: vertical;
        }

        textarea:focus, select:focus, input[type="text"]:focus {
            outline: none;
            border-color: rgba(184,92,56,0.4);
            box-shadow: 0 0 0 4px rgba(184,92,56,0.08);
        }

        .action-row {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }

        .btn {
            border: none;
            border-radius: 999px;
            padding: 12px 20px;
            font: inherit;
            font-weight: 700;
            cursor: pointer;
            transition: 180ms ease;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            text-decoration: none;
        }

        .btn.primary {
            background: linear-gradient(135deg, var(--accent), var(--accent-deep));
            color: white;
            box-shadow: 0 10px 24px rgba(184, 92, 56, 0.26);
        }

        .btn.secondary {
            background: #f5eee4;
            color: var(--ink);
            border: 1px solid rgba(93,107,122,0.14);
        }

        .btn:hover { transform: translateY(-1px); }

        .upload-box {
            margin-top: 14px;
            border: 1px dashed rgba(184,92,56,0.35);
            background: #fcf6ee;
            border-radius: 18px;
            padding: 16px;
        }

        .upload-dropzone {
            border: 1px dashed rgba(93,107,122,0.25);
            border-radius: 16px;
            background: rgba(255,255,255,0.8);
            padding: 18px;
            text-align: center;
            color: var(--muted);
            transition: 160ms ease;
        }

        .upload-dropzone.dragover {
            border-color: rgba(184,92,56,0.45);
            background: rgba(239,199,166,0.16);
            color: var(--accent-deep);
        }

        .upload-dropzone strong {
            display: block;
            color: var(--ink);
            margin-bottom: 6px;
            font-size: 15px;
        }

        .upload-note {
            margin-top: 10px;
            font-size: 12px;
            color: var(--muted);
            line-height: 1.7;
        }

        .upload-meta {
            margin-top: 12px;
            font-size: 13px;
            color: var(--accent-deep);
            line-height: 1.6;
        }

        .mini-stats {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-top: 18px;
        }

        .mini-stat {
            background: #fff;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 14px;
        }

        .mini-stat .k {
            font-size: 12px;
            color: var(--muted);
        }

        .mini-stat .v {
            margin-top: 8px;
            font-size: 22px;
            font-weight: 800;
        }

        .sentiment-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 10px 16px;
            border-radius: 999px;
            color: white;
            font-weight: 800;
            font-size: 15px;
        }

        .positive { background: linear-gradient(135deg, #0f766e, #14b8a6); }
        .negative { background: linear-gradient(135deg, #b42318, #ef4444); }

        .result-box {
            background: #fff;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 18px;
        }

        .muted {
            color: var(--muted);
            font-size: 14px;
            line-height: 1.7;
        }

        .metric-list {
            display: grid;
            gap: 10px;
            margin-top: 14px;
        }

        .metric-item {
            display: grid;
            grid-template-columns: 160px 1fr 64px;
            align-items: center;
            gap: 10px;
            font-size: 14px;
        }

        .bar {
            height: 10px;
            background: #ebe4da;
            border-radius: 999px;
            overflow: hidden;
        }

        .bar > span {
            display: block;
            height: 100%;
            border-radius: 999px;
        }

        .table-wrap {
            border: 1px solid var(--line);
            border-radius: 18px;
            overflow: hidden;
            background: white;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }

        th, td {
            padding: 12px 14px;
            border-bottom: 1px solid rgba(93,107,122,0.12);
            text-align: left;
            vertical-align: top;
        }

        th {
            background: #f8f2ea;
            font-size: 13px;
            color: var(--muted);
        }

        tr:last-child td { border-bottom: none; }

        .analysis-grid {
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 18px;
        }

        .tag-cloud {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 14px;
        }

        .tag {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 9px 14px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
        }

        .tag.pos {
            background: rgba(15, 118, 110, 0.1);
            color: var(--teal);
        }

        .tag.neg {
            background: rgba(180, 35, 24, 0.1);
            color: var(--rose);
        }

        .wordcloud-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 18px;
        }

        .wordcloud-box img {
            width: 100%;
            border-radius: 16px;
            border: 1px solid var(--line);
            background: white;
        }

        .loading {
            display: none;
            margin-top: 12px;
            color: var(--muted);
            font-size: 14px;
        }

        .loading.active { display: block; }

        .error {
            background: rgba(180, 35, 24, 0.08);
            border: 1px solid rgba(180, 35, 24, 0.16);
            color: var(--rose);
            border-radius: 16px;
            padding: 14px 16px;
            margin-top: 14px;
            font-size: 14px;
        }

        .object-score {
            font-size: 44px;
            font-weight: 900;
            color: var(--accent-deep);
            line-height: 1;
            margin: 10px 0 6px;
        }

        @media (max-width: 1080px) {
            .workspace, .analysis-grid { grid-template-columns: 1fr; }
            .sidebar { position: static; }
            .overview, .mini-stats, .card-grid, .wordcloud-grid { grid-template-columns: 1fr 1fr; }
        }

        @media (max-width: 720px) {
            .shell { padding: 16px 12px 28px; }
            .hero h1 { font-size: 30px; }
            .overview, .mini-stats, .card-grid, .wordcloud-grid { grid-template-columns: 1fr; }
            .metric-item { grid-template-columns: 1fr; }
            .section-head { flex-direction: column; align-items: flex-start; }
        }
    </style>
</head>
<body>
    <div class="shell">
        <section class="hero">
            <div class="eyebrow">Sentiment Workbench</div>
            <h1>中文评论情感分析工作台</h1>
            <p>面向单条评论、批量评论和对象级评论集合的统一分析界面。支持多模型对比、情感占比汇总、关键词观察和综合评价输出，适合课程设计展示与轻量应用场景。</p>
            <div class="overview">
                <div class="overview-card">
                    <div class="label">分析模式</div>
                    <div class="value">3</div>
                    <div class="sub">单条预测 / 批量处理 / 对象分析</div>
                </div>
                <div class="overview-card">
                    <div class="label">模型支持</div>
                    <div class="value">4+</div>
                    <div class="sub">SVM、TextCNN、BiLSTM、BERT、集成预测</div>
                </div>
                <div class="overview-card">
                    <div class="label">数据上限</div>
                    <div class="value">100</div>
                    <div class="sub">一次最多分析 100 条评论</div>
                </div>
                <div class="overview-card">
                    <div class="label">输出类型</div>
                    <div class="value">可视化</div>
                    <div class="sub">结果表、占比、词云、综合结论</div>
                </div>
            </div>
        </section>

        <div class="workspace">
            <aside class="panel sidebar">
                <div class="nav-title">工作区</div>
                <div class="tab-list">
                    <button class="tab-btn active" data-tab="single">
                        <strong>单条预测</strong>
                        <span>输入一条评论，查看情感标签、置信度和多模型结果。</span>
                    </button>
                    <button class="tab-btn" data-tab="batch">
                        <strong>批量处理</strong>
                        <span>粘贴多条评论，快速统计积极率、消极率与详细结果。</span>
                    </button>
                    <button class="tab-btn" data-tab="object">
                        <strong>对象分析</strong>
                        <span>汇总一个对象的全部评论，生成词云、关键词和综合评价。</span>
                    </button>
                </div>
                <div class="sidebar-note">
                    建议展示顺序：
                    <br>1. 先演示单条评论识别能力
                    <br>2. 再展示批量评论统计结果
                    <br>3. 最后用对象分析页做答辩亮点展示
                    <div class="action-row" style="margin-top:14px;">
                        <a class="btn secondary" href="/showcase" target="_blank">打开成果展示页</a>
                    </div>
                </div>
            </aside>

            <main class="panel content">
                <section class="tab-panel active" id="panel-single">
                    <div class="section-head">
                        <div>
                            <h2>单条评论预测</h2>
                            <p>适合快速验证模型判断结果，也适合演示多模型在同一文本上的差异。</p>
                        </div>
                    </div>
                    <div class="card-grid">
                        <div class="card">
                            <div class="field">
                                <label for="singleModel">选择模型</label>
                                <select id="singleModel">
                                    <option value="all">集成预测</option>
                                    <option value="svm">SVM + TF-IDF</option>
                                    <option value="textcnn">TextCNN</option>
                                    <option value="bilstm">BiLSTM</option>
                                    <option value="bert">BERT</option>
                                </select>
                            </div>
                            <div class="field">
                                <label for="singleText">输入评论文本</label>
                                <textarea id="singleText" placeholder="例如：这家酒店位置方便，房间整洁，服务态度很好，下次还会再来。"></textarea>
                            </div>
                            <div class="action-row">
                                <button class="btn primary" onclick="analyzeSingle()">开始分析</button>
                                <button class="btn secondary" onclick="fillSingleDemo()">填充示例</button>
                            </div>
                            <div class="loading" id="singleLoading">正在调用模型进行预测...</div>
                            <div id="singleError"></div>
                        </div>
                        <div class="card">
                            <div id="singleResult" class="result-box">
                                <div class="muted">结果区域将展示情感判断、置信度和各模型预测细节。</div>
                            </div>
                        </div>
                    </div>
                </section>

                <section class="tab-panel" id="panel-batch">
                    <div class="section-head">
                        <div>
                            <h2>批量评论处理</h2>
                            <p>每行一条评论，系统将自动完成批量情感预测，并输出对象级统计结果。</p>
                        </div>
                    </div>
                    <div class="card-grid">
                        <div class="card">
                            <div class="field">
                                <label for="batchModel">选择模型</label>
                                <select id="batchModel">
                                    <option value="all">集成预测</option>
                                    <option value="svm">SVM + TF-IDF</option>
                                    <option value="textcnn">TextCNN</option>
                                    <option value="bilstm">BiLSTM</option>
                                    <option value="bert">BERT</option>
                                </select>
                            </div>
                            <div class="field">
                                <label for="batchTexts">批量评论输入</label>
                                <textarea id="batchTexts" placeholder="无空行时默认按每行一条解析；如果某条评论需要换行，请在评论与评论之间保留一个空行。最多 100 条。"></textarea>
                            </div>
                            <div class="upload-box">
                                <div class="upload-dropzone" id="batchDropzone" onclick="triggerUpload('batch')">
                                    <strong>拖拽或点击上传批量评论文件</strong>
                                    支持 `.txt`、`.csv`、`.xls`、`.xlsx`
                                </div>
                                <div class="action-row" style="margin-top:12px;">
                                    <button class="btn secondary" type="button" onclick="triggerUpload('batch')">选择文件</button>
                                </div>
                                <div class="upload-note">
                                    `.txt` 建议使用“空行分隔评论”；`.csv` / Excel 推荐使用 `text` 或 `review` 列。
                                </div>
                                <div class="upload-meta" id="batchUploadMeta"></div>
                            </div>
                            <div class="action-row">
                                <button class="btn primary" onclick="analyzeBatch()">批量分析</button>
                                <button class="btn secondary" onclick="fillBatchDemo()">填充示例</button>
                            </div>
                            <div class="loading" id="batchLoading">正在批量处理评论...</div>
                            <div id="batchError"></div>
                        </div>
                        <div class="card">
                            <div id="batchSummary" class="result-box">
                                <div class="muted">这里将展示样本数、积极率、消极率和平均置信度。</div>
                            </div>
                        </div>
                        <div class="card wide">
                            <div id="batchTable" class="muted">批量预测完成后，这里将显示逐条评论的分析结果。</div>
                        </div>
                    </div>
                </section>

                <section class="tab-panel" id="panel-object">
                    <div class="section-head">
                        <div>
                            <h2>对象综合分析</h2>
                            <p>输入对象名称和一组评论，生成情感占比、关键词、正负词云和综合评价结论。</p>
                        </div>
                    </div>
                    <div class="card-grid">
                        <div class="card">
                            <div class="field">
                                <label for="objectName">对象名称</label>
                                <input id="objectName" type="text" placeholder="例如：海景大酒店">
                            </div>
                            <div class="field">
                                <label for="objectModel">选择模型</label>
                                <select id="objectModel">
                                    <option value="all">集成预测</option>
                                    <option value="svm">SVM + TF-IDF</option>
                                    <option value="textcnn">TextCNN</option>
                                    <option value="bilstm">BiLSTM</option>
                                    <option value="bert">BERT</option>
                                </select>
                            </div>
                            <div class="field">
                                <label for="objectTexts">对象全部评论</label>
                                <textarea id="objectTexts" placeholder="无空行时默认按每行一条解析；如果单条评论需要换行，请在不同评论之间保留空行。建议至少输入 10 条。"></textarea>
                            </div>
                            <div class="upload-box">
                                <div class="upload-dropzone" id="objectDropzone" onclick="triggerUpload('object')">
                                    <strong>拖拽或点击上传对象评论文件</strong>
                                    支持 `.txt`、`.csv`、`.xls`、`.xlsx`
                                </div>
                                <div class="action-row" style="margin-top:12px;">
                                    <button class="btn secondary" type="button" onclick="triggerUpload('object')">选择文件</button>
                                </div>
                                <div class="upload-note">
                                    上传后会自动填充对象评论；若文件名为酒店或商品名，可直接作为对象名称。
                                </div>
                                <div class="upload-meta" id="objectUploadMeta"></div>
                            </div>
                            <div class="action-row">
                                <button class="btn primary" onclick="analyzeObject()">生成综合分析</button>
                                <button class="btn secondary" onclick="fillObjectDemo()">填充示例</button>
                            </div>
                            <div class="loading" id="objectLoading">正在生成对象级综合分析...</div>
                            <div id="objectError"></div>
                        </div>
                        <div class="card">
                            <div id="objectSummary" class="result-box">
                                <div class="muted">这里将展示综合评分、情感分布和系统自动生成的总体评价。</div>
                            </div>
                        </div>
                        <div class="card wide">
                            <div id="objectKeywords" class="analysis-grid">
                                <div class="result-box muted">关键词分析结果将在这里展示。</div>
                                <div class="result-box muted">情感结构总结将在这里展示。</div>
                            </div>
                        </div>
                        <div class="card wide">
                            <div id="objectWordclouds" class="wordcloud-grid">
                                <div class="result-box muted">正向词云将在这里展示。</div>
                                <div class="result-box muted">负向词云将在这里展示。</div>
                            </div>
                        </div>
                    </div>
                </section>
            </main>
        </div>
    </div>

    <input id="batchFileInput" type="file" accept=".txt,.csv,.xls,.xlsx" hidden>
    <input id="objectFileInput" type="file" accept=".txt,.csv,.xls,.xlsx" hidden>

    <script>
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                document.getElementById(`panel-${btn.dataset.tab}`).classList.add('active');
            });
        });

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        }

        function showError(targetId, message) {
            document.getElementById(targetId).innerHTML = message ? `<div class="error">${escapeHtml(message)}</div>` : '';
        }

        function toggleLoading(id, loading) {
            document.getElementById(id).classList.toggle('active', loading);
        }

        function parseReviewTextBlock(rawText) {
            const normalized = (rawText || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim();
            if (!normalized) return [];
            const hasBlankLine = /\n\s*\n/.test(normalized);
            if (hasBlankLine) {
                return normalized
                    .split(/\n\s*\n+/)
                    .map(block => block.split('\n').map(line => line.trim()).filter(Boolean).join(' '))
                    .filter(Boolean);
            }
            return normalized.split('\n').map(line => line.trim()).filter(Boolean);
        }

        function setUploadMeta(mode, message) {
            const target = document.getElementById(`${mode}UploadMeta`);
            if (target) target.textContent = message || '';
        }

        function triggerUpload(mode) {
            const input = document.getElementById(`${mode}FileInput`);
            if (input) input.click();
        }

        async function uploadReviewFile(mode, file) {
            if (!file) return;
            showError(mode === 'batch' ? 'batchError' : 'objectError', '');
            setUploadMeta(mode, `正在解析文件：${file.name}`);

            const formData = new FormData();
            formData.append('file', file);
            formData.append('mode', mode);

            try {
                const response = await fetch('/api/upload_reviews', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                if (!response.ok || data.error) {
                    throw new Error(data.error || '文件解析失败');
                }

                const textareaId = mode === 'batch' ? 'batchTexts' : 'objectTexts';
                document.getElementById(textareaId).value = (data.texts || []).join('\n\n');
                if (mode === 'object' && data.object_name && !document.getElementById('objectName').value.trim()) {
                    document.getElementById('objectName').value = data.object_name;
                }
                setUploadMeta(mode, `已载入 ${data.count} 条评论，来源文件：${data.filename}`);
            } catch (err) {
                setUploadMeta(mode, '');
                showError(mode === 'batch' ? 'batchError' : 'objectError', err.message);
            }
        }

        function setupUploadInput(mode) {
            const input = document.getElementById(`${mode}FileInput`);
            const dropzone = document.getElementById(`${mode}Dropzone`);
            if (!input || !dropzone) return;

            input.addEventListener('change', event => {
                const file = event.target.files && event.target.files[0];
                uploadReviewFile(mode, file);
                event.target.value = '';
            });

            ['dragenter', 'dragover'].forEach(name => {
                dropzone.addEventListener(name, event => {
                    event.preventDefault();
                    dropzone.classList.add('dragover');
                });
            });

            ['dragleave', 'dragend', 'drop'].forEach(name => {
                dropzone.addEventListener(name, event => {
                    event.preventDefault();
                    dropzone.classList.remove('dragover');
                });
            });

            dropzone.addEventListener('drop', event => {
                const file = event.dataTransfer.files && event.dataTransfer.files[0];
                uploadReviewFile(mode, file);
            });
        }

        function fillSingleDemo() {
            document.getElementById('singleText').value = '房间很干净，前台服务态度很好，早餐种类也比较丰富，整体体验不错。';
        }

        function fillBatchDemo() {
            document.getElementById('batchTexts').value = [
                '位置很好，出行方便，房间干净整洁。',
                '隔音太差了，晚上一直听到走廊声音。',
                '前台办理入住很快，\n服务人员还主动帮我处理了行程问题。',
                '卫生一般，空调噪音比较大。',
                '早餐丰富，性价比高，下次还会选择这里。'
            ].join('\x0A\x0A');
        }

        function fillObjectDemo() {
            document.getElementById('objectName').value = '海景大酒店';
            document.getElementById('objectTexts').value = [
                '海景很漂亮，服务人员态度热情。',
                '房间卫生不错，住得比较舒服。',
                '早餐选择挺多，整体体验满意。',
                '位置方便，出门就是商业街。',
                '浴室排水有点慢，但还能接受。',
                '隔音一般，晚上偶尔会听到外面声音。\n早上起来时走廊也有点吵。',
                '前台处理问题比较及时。',
                '床品干净，睡眠体验较好。',
                '价格稍高，不过整体质量不错。',
                '适合出差和旅游入住。'
            ].join('\n\n');
        }

        async function analyzeSingle() {
            const text = document.getElementById('singleText').value.trim();
            const model = document.getElementById('singleModel').value;
            showError('singleError', '');
            if (!text) {
                showError('singleError', '请输入待分析的评论文本。');
                return;
            }

            toggleLoading('singleLoading', true);
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, model })
                });
                const data = await response.json();
                toggleLoading('singleLoading', false);
                if (!response.ok || data.error) {
                    showError('singleError', data.error || '请求失败');
                    return;
                }
                renderSingleResult(data);
            } catch (err) {
                toggleLoading('singleLoading', false);
                showError('singleError', err.message);
            }
        }

        function renderSingleResult(data) {
            const isPositive = data.label === '积极';
            const badgeClass = isPositive ? 'positive' : 'negative';
            const probabilityPositive = (data.probability_positive * 100).toFixed(1);

            const rows = (data.model_results || []).map(item => {
                const barColor = item.pred === 1 ? '#0f766e' : '#b42318';
                return `
                    <div class="metric-item">
                        <div>${escapeHtml(item.model)}</div>
                        <div class="bar"><span style="width:${(item.prob * 100).toFixed(1)}%; background:${barColor};"></span></div>
                        <div>${(item.prob * 100).toFixed(1)}%</div>
                    </div>
                `;
            }).join('');

            document.getElementById('singleResult').innerHTML = `
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:14px; flex-wrap:wrap;">
                    <div>
                        <div class="sentiment-pill ${badgeClass}">${data.label}</div>
                        <div class="muted" style="margin-top:12px;">模型：${escapeHtml(data.model_used)}</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="muted">综合置信度</div>
                        <div style="font-size:36px; font-weight:900;">${(data.confidence * 100).toFixed(1)}%</div>
                    </div>
                </div>
                <div class="mini-stats">
                    <div class="mini-stat"><div class="k">积极概率</div><div class="v">${probabilityPositive}%</div></div>
                    <div class="mini-stat"><div class="k">结果类型</div><div class="v">${isPositive ? '正向' : '负向'}</div></div>
                    <div class="mini-stat"><div class="k">模型数量</div><div class="v">${(data.model_results || []).length}</div></div>
                    <div class="mini-stat"><div class="k">文本长度</div><div class="v">${(data.text || '').length}</div></div>
                </div>
                <div style="margin-top:18px; font-size:14px; line-height:1.8; background:#f8f2ea; border-radius:16px; padding:14px;">
                    <strong>评论原文：</strong>${escapeHtml(data.text)}
                </div>
                <div class="metric-list">${rows || '<div class="muted">当前仅有一个模型结果。</div>'}</div>
            `;
        }

        async function analyzeBatch() {
            const model = document.getElementById('batchModel').value;
            const texts = parseReviewTextBlock(document.getElementById('batchTexts').value);

            showError('batchError', '');
            if (!texts.length) {
                showError('batchError', '请至少输入一条评论。');
                return;
            }

            toggleLoading('batchLoading', true);
            try {
                const response = await fetch('/api/batch_predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ texts, model })
                });
                const data = await response.json();
                toggleLoading('batchLoading', false);
                if (!response.ok || data.error) {
                    showError('batchError', data.error || '请求失败');
                    return;
                }
                renderBatchResult(data);
            } catch (err) {
                toggleLoading('batchLoading', false);
                showError('batchError', err.message);
            }
        }

        function renderBatchResult(data) {
            const summary = data.summary;
            document.getElementById('batchSummary').innerHTML = `
                <div class="mini-stats" style="margin-top:0;">
                    <div class="mini-stat"><div class="k">评论总数</div><div class="v">${summary.total}</div></div>
                    <div class="mini-stat"><div class="k">积极率</div><div class="v">${(summary.positive_ratio * 100).toFixed(1)}%</div></div>
                    <div class="mini-stat"><div class="k">消极率</div><div class="v">${(summary.negative_ratio * 100).toFixed(1)}%</div></div>
                    <div class="mini-stat"><div class="k">平均置信度</div><div class="v">${(summary.avg_confidence * 100).toFixed(1)}%</div></div>
                </div>
                <div style="margin-top:18px;" class="muted">
                    综合评分按照积极评论占比计算，当前对象情感得分为 <strong>${summary.score}</strong> / 100。
                </div>
            `;

            const rows = data.results.map((item, idx) => `
                <tr>
                    <td>${idx + 1}</td>
                    <td>${escapeHtml(item.label)}</td>
                    <td>${(item.confidence * 100).toFixed(1)}%</td>
                    <td>${escapeHtml(item.text)}</td>
                </tr>
            `).join('');

            document.getElementById('batchTable').innerHTML = `
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th style="width:64px;">序号</th>
                                <th style="width:90px;">结果</th>
                                <th style="width:120px;">置信度</th>
                                <th>评论内容</th>
                            </tr>
                        </thead>
                        <tbody>${rows}</tbody>
                    </table>
                </div>
            `;
        }

        async function analyzeObject() {
            const objectName = document.getElementById('objectName').value.trim() || '当前对象';
            const model = document.getElementById('objectModel').value;
            const texts = parseReviewTextBlock(document.getElementById('objectTexts').value);

            showError('objectError', '');
            if (!texts.length) {
                showError('objectError', '请输入该对象的评论集合。');
                return;
            }

            toggleLoading('objectLoading', true);
            try {
                const response = await fetch('/api/object_analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ object_name: objectName, texts, model })
                });
                const data = await response.json();
                toggleLoading('objectLoading', false);
                if (!response.ok || data.error) {
                    showError('objectError', data.error || '请求失败');
                    return;
                }
                renderObjectResult(data);
            } catch (err) {
                toggleLoading('objectLoading', false);
                showError('objectError', err.message);
            }
        }

        function renderObjectResult(data) {
            const summary = data.summary;
            document.getElementById('objectSummary').innerHTML = `
                <div class="muted">${escapeHtml(data.object_name)} 的情感结构概览</div>
                <div class="object-score">${summary.score}</div>
                <div class="muted">综合评分 / 100</div>
                <div class="mini-stats">
                    <div class="mini-stat"><div class="k">评论总数</div><div class="v">${summary.total}</div></div>
                    <div class="mini-stat"><div class="k">积极评论</div><div class="v">${summary.positive}</div></div>
                    <div class="mini-stat"><div class="k">消极评论</div><div class="v">${summary.negative}</div></div>
                    <div class="mini-stat"><div class="k">平均置信度</div><div class="v">${(summary.avg_confidence * 100).toFixed(1)}%</div></div>
                </div>
                <div style="margin-top:16px; line-height:1.8; font-size:14px; background:#f8f2ea; border-radius:16px; padding:14px;">
                    <strong>综合评价：</strong>${escapeHtml(data.conclusion)}
                </div>
            `;

            const positiveTags = data.top_positive_words.map(item =>
                `<span class="tag pos">${escapeHtml(item.word)} <small>${item.count}</small></span>`
            ).join('');
            const negativeTags = data.top_negative_words.map(item =>
                `<span class="tag neg">${escapeHtml(item.word)} <small>${item.count}</small></span>`
            ).join('');

            document.getElementById('objectKeywords').innerHTML = `
                <div class="result-box">
                    <strong>积极关键词</strong>
                    <div class="tag-cloud">${positiveTags || '<span class="muted">暂无明显积极关键词</span>'}</div>
                </div>
                <div class="result-box">
                    <strong>消极关键词</strong>
                    <div class="tag-cloud">${negativeTags || '<span class="muted">暂无明显消极关键词</span>'}</div>
                </div>
            `;

            const posCloud = data.positive_wordcloud
                ? `<img alt="正向词云" src="data:image/png;base64,${data.positive_wordcloud}">`
                : `<div class="muted">暂无正向词云</div>`;
            const negCloud = data.negative_wordcloud
                ? `<img alt="负向词云" src="data:image/png;base64,${data.negative_wordcloud}">`
                : `<div class="muted">暂无负向词云</div>`;

            document.getElementById('objectWordclouds').innerHTML = `
                <div class="wordcloud-box">
                    <div class="result-box">
                        <strong>${escapeHtml(data.object_name)} · 正向词云</strong>
                        <div style="margin-top:14px;">${posCloud}</div>
                    </div>
                </div>
                <div class="wordcloud-box">
                    <div class="result-box">
                        <strong>${escapeHtml(data.object_name)} · 负向词云</strong>
                        <div style="margin-top:14px;">${negCloud}</div>
                    </div>
                </div>
            `;
        }

        setupUploadInput('batch');
        setupUploadInput('object');

        document.addEventListener('keydown', function(e) {
            if (e.ctrlKey && e.key === 'Enter') {
                const active = document.querySelector('.tab-panel.active');
                if (active && active.id === 'panel-single') analyzeSingle();
                if (active && active.id === 'panel-batch') analyzeBatch();
                if (active && active.id === 'panel-object') analyzeObject();
            }
        });
    </script>
</body>
</html>
'''

SHOWCASE_TEMPLATE = r'''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>课设成果展示</title>
    <style>
        :root {
            --bg: #f2eadf;
            --ink: #1f2937;
            --muted: #6b7280;
            --card: rgba(255,255,255,0.86);
            --line: rgba(31,41,55,0.12);
            --accent: #b55d38;
            --accent-deep: #8d3f22;
            --green: #0f766e;
            --shadow: 0 28px 60px rgba(66, 39, 22, 0.14);
        }

        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
            color: var(--ink);
            background:
                radial-gradient(circle at top left, rgba(181,93,56,0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(15,118,110,0.10), transparent 24%),
                linear-gradient(180deg, #fbf5ec 0%, #efe5d7 100%);
        }

        .wrap {
            max-width: 1360px;
            margin: 0 auto;
            padding: 28px 18px 56px;
        }

        .hero {
            background: linear-gradient(135deg, rgba(255,251,245,0.96), rgba(250,239,225,0.92));
            border: 1px solid rgba(181,93,56,0.14);
            border-radius: 30px;
            box-shadow: var(--shadow);
            padding: 30px;
        }

        .eyebrow {
            display: inline-flex;
            padding: 8px 14px;
            border-radius: 999px;
            background: rgba(181,93,56,0.10);
            color: var(--accent-deep);
            font-size: 13px;
            font-weight: 700;
        }

        h1 {
            margin: 16px 0 10px;
            font-size: 44px;
            line-height: 1.1;
        }

        .hero p {
            margin: 0;
            max-width: 860px;
            color: var(--muted);
            line-height: 1.8;
        }

        .hero-actions {
            margin-top: 18px;
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }

        .btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 12px 18px;
            border-radius: 999px;
            text-decoration: none;
            font-weight: 700;
            border: 1px solid rgba(31,41,55,0.10);
            background: rgba(255,255,255,0.85);
            color: var(--ink);
        }

        .btn.primary {
            border: none;
            color: white;
            background: linear-gradient(135deg, var(--accent), var(--accent-deep));
            box-shadow: 0 12px 28px rgba(181,93,56,0.26);
        }

        .metrics {
            margin-top: 22px;
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
        }

        .metric-card, .panel {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 24px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
        }

        .metric-card {
            padding: 18px;
        }

        .metric-card .k {
            font-size: 12px;
            color: var(--muted);
            margin-bottom: 10px;
        }

        .metric-card .v {
            font-size: 32px;
            font-weight: 900;
        }

        .metric-card .s {
            margin-top: 8px;
            color: var(--muted);
            font-size: 13px;
        }

        .layout {
            margin-top: 22px;
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 18px;
        }

        .panel {
            padding: 22px;
        }

        .panel h2 {
            margin: 0 0 14px;
            font-size: 24px;
        }

        .panel p, .panel li, .panel td, .panel th {
            font-size: 14px;
            line-height: 1.7;
        }

        .muted {
            color: var(--muted);
        }

        .progress-list {
            display: grid;
            gap: 14px;
        }

        .progress-item {
            border: 1px solid var(--line);
            border-radius: 18px;
            background: #fff;
            padding: 16px;
        }

        .progress-head {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: center;
            margin-bottom: 10px;
        }

        .progress-head strong {
            font-size: 16px;
        }

        .progress-bar {
            height: 10px;
            border-radius: 999px;
            background: #efe9df;
            overflow: hidden;
            margin-bottom: 10px;
        }

        .progress-bar span {
            display: block;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--accent), var(--green));
        }

        .table-wrap {
            overflow: auto;
            border: 1px solid var(--line);
            border-radius: 18px;
            background: white;
        }

        table {
            width: 100%;
            border-collapse: collapse;
        }

        th, td {
            padding: 12px 14px;
            border-bottom: 1px solid rgba(31,41,55,0.08);
            text-align: left;
            white-space: nowrap;
        }

        th {
            background: #fbf7f1;
            font-size: 13px;
            color: var(--muted);
        }

        .asset-grid, .demo-grid, .highlight-list {
            display: grid;
            gap: 14px;
        }

        .asset-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .asset-card {
            border: 1px solid var(--line);
            border-radius: 20px;
            background: #fff;
            padding: 14px;
        }

        .asset-card img {
            display: block;
            width: 100%;
            border-radius: 14px;
            border: 1px solid rgba(31,41,55,0.08);
            background: #faf6ef;
        }

        .asset-card strong {
            display: block;
            margin-bottom: 10px;
        }

        .demo-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }

        .demo-file {
            background: #fff;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 16px;
        }

        .demo-file a {
            color: var(--accent-deep);
            text-decoration: none;
            font-weight: 700;
        }

        .highlight-list {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .highlight {
            background: #fff;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 16px;
        }

        @media (max-width: 1080px) {
            .metrics, .layout, .asset-grid, .demo-grid, .highlight-list {
                grid-template-columns: 1fr;
            }
            h1 { font-size: 34px; }
        }
    </style>
</head>
<body>
    <div class="wrap">
        <section class="hero">
            <div class="eyebrow">Course Project Showcase</div>
            <h1>中文情感分析课设成果展示页</h1>
            <p>这个页面用于答辩录屏与成果汇报，直接汇总数据规模、模型效果、目标完成度、功能实现路径和可视化结果。内容读取当前仓库中的训练产物与评估文件，不依赖手工截图。</p>
            <div class="hero-actions">
                <a class="btn primary" href="/">返回分析工作台</a>
                <a class="btn" href="/assets/evaluation/model_comparison_bar.png" target="_blank">打开模型柱状图</a>
                <a class="btn" href="/assets/evaluation/model_comparison_radar.png" target="_blank">打开雷达图</a>
            </div>
            <div id="heroMetrics" class="metrics"></div>
        </section>

        <div class="layout">
            <section class="panel">
                <h2>目标完成度</h2>
                <div id="progressList" class="progress-list"></div>
            </section>
            <section class="panel">
                <h2>答辩讲述重点</h2>
                <div id="highlightList" class="highlight-list"></div>
            </section>
        </div>

        <div class="layout">
            <section class="panel">
                <h2>模型结果总览</h2>
                <div id="modelTable" class="table-wrap"></div>
            </section>
            <section class="panel">
                <h2>数据集状态</h2>
                <div id="datasetInfo" class="muted"></div>
            </section>
        </div>

        <section class="panel" style="margin-top:18px;">
            <h2>可视化产物</h2>
            <div id="assetGrid" class="asset-grid"></div>
        </section>

        <section class="panel" style="margin-top:18px;">
            <h2>演示文件下载</h2>
            <p class="muted">这些文件可直接用于展示上传功能。TXT 采用空行分隔评论，CSV/Excel 使用标准文本列。</p>
            <div id="demoGrid" class="demo-grid"></div>
        </section>
    </div>

    <script>
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        }

        function toPercent(value) {
            const num = Number(value || 0);
            return `${(num * 100).toFixed(2)}%`;
        }

        fetch('/api/showcase_data')
            .then(response => response.json())
            .then(data => {
                document.getElementById('heroMetrics').innerHTML = `
                    <div class="metric-card">
                        <div class="k">总体完成度</div>
                        <div class="v">${data.completion}%</div>
                        <div class="s">按关键目标自动汇总</div>
                    </div>
                    <div class="metric-card">
                        <div class="k">数据总量</div>
                        <div class="v">${data.dataset.total}</div>
                        <div class="s">训练 ${data.dataset.train} / 验证 ${data.dataset.val} / 测试 ${data.dataset.test}</div>
                    </div>
                    <div class="metric-card">
                        <div class="k">模型数量</div>
                        <div class="v">${data.comparison.length}</div>
                        <div class="s">传统模型、深度学习、BERT</div>
                    </div>
                    <div class="metric-card">
                        <div class="k">最佳模型</div>
                        <div class="v">${escapeHtml((data.comparison[0] || {}).模型 || '-')}</div>
                        <div class="s">F1 ${(Number((data.comparison[0] || {}).F1分数 || 0)).toFixed(4)}</div>
                    </div>
                `;

                document.getElementById('progressList').innerHTML = data.tasks.map(task => `
                    <div class="progress-item">
                        <div class="progress-head">
                            <strong>${escapeHtml(task.name)}</strong>
                            <span>${task.progress}%</span>
                        </div>
                        <div class="progress-bar"><span style="width:${task.progress}%;"></span></div>
                        <div>${escapeHtml(task.summary)}</div>
                        <div class="muted">实现依据：${escapeHtml(task.evidence)}</div>
                    </div>
                `).join('');

                document.getElementById('highlightList').innerHTML = data.highlights.map(item => `
                    <div class="highlight">${escapeHtml(item)}</div>
                `).join('');

                const tableRows = data.comparison.map(row => `
                    <tr>
                        <td>${escapeHtml(row.模型)}</td>
                        <td>${escapeHtml(row.类型)}</td>
                        <td>${Number(row.准确率 || 0).toFixed(4)}</td>
                        <td>${Number(row.精确率 || 0).toFixed(4)}</td>
                        <td>${Number(row.召回率 || 0).toFixed(4)}</td>
                        <td>${Number(row.F1分数 || 0).toFixed(4)}</td>
                        <td>${Number(row.AUC || 0).toFixed(4)}</td>
                    </tr>
                `).join('');

                document.getElementById('modelTable').innerHTML = `
                    <table>
                        <thead>
                            <tr>
                                <th>模型</th>
                                <th>类型</th>
                                <th>Accuracy</th>
                                <th>Precision</th>
                                <th>Recall</th>
                                <th>F1</th>
                                <th>AUC</th>
                            </tr>
                        </thead>
                        <tbody>${tableRows}</tbody>
                    </table>
                `;

                const trainPos = data.dataset.train_labels['1'] || 0;
                const trainNeg = data.dataset.train_labels['0'] || 0;
                const valPos = data.dataset.val_labels['1'] || 0;
                const valNeg = data.dataset.val_labels['0'] || 0;
                const testPos = data.dataset.test_labels['1'] || 0;
                const testNeg = data.dataset.test_labels['0'] || 0;
                document.getElementById('datasetInfo').innerHTML = `
                    <p>当前项目使用真实酒店评论数据集，并已完成训练 / 验证 / 测试切分。</p>
                    <p>训练集：${data.dataset.train} 条，正向 ${trainPos}，负向 ${trainNeg}</p>
                    <p>验证集：${data.dataset.val} 条，正向 ${valPos}，负向 ${valNeg}</p>
                    <p>测试集：${data.dataset.test} 条，正向 ${testPos}，负向 ${testNeg}</p>
                    <p>说明：当前数据集正向样本占比较高，因此答辩时建议重点讲 F1、Recall 和 AUC，而不仅是 Accuracy。</p>
                `;

                document.getElementById('assetGrid').innerHTML = data.assets.map(item => `
                    <div class="asset-card">
                        <strong>${escapeHtml(item.label)}</strong>
                        <a href="${item.url}" target="_blank"><img src="${item.url}" alt="${escapeHtml(item.label)}"></a>
                    </div>
                `).join('');

                document.getElementById('demoGrid').innerHTML = data.demo_files.map(item => `
                    <div class="demo-file">
                        <a href="${item.url}" target="_blank">${escapeHtml(item.name)}</a>
                        <div class="muted" style="margin-top:8px;">约 ${item.size_kb} KB</div>
                    </div>
                `).join('') || '<div class="muted">当前未找到演示文件。</div>';
            });
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/showcase')
def showcase():
    return render_template_string(SHOWCASE_TEMPLATE)


@app.route('/api/showcase_data', methods=['GET'])
def showcase_data():
    return jsonify(load_showcase_payload())


@app.route('/api/upload_reviews', methods=['POST'])
def upload_reviews():
    file_storage = request.files.get('file')
    if file_storage is None:
        return jsonify({'error': '请上传文件。'}), 400

    try:
        texts, object_name = parse_uploaded_reviews(file_storage)
    except Exception as exc:
        return jsonify({'error': str(exc)}), 400

    return jsonify({
        'filename': file_storage.filename,
        'count': len(texts),
        'texts': texts,
        'object_name': object_name,
    })


@app.route('/assets/<section>/<path:filename>', methods=['GET'])
def serve_assets(section, filename):
    allowed = {
        'evaluation': EVAL_DIR,
        'models': MODELS_DIR,
        'demo': DEMO_DIR,
    }
    base_dir = allowed.get(section)
    if base_dir is None:
        return jsonify({'error': '不支持的资源目录'}), 404
    return send_from_directory(base_dir, filename)


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    text = str(data.get('text', '')).strip()
    model_type = data.get('model', 'all')

    if not text:
        return jsonify({'error': '文本不能为空'}), 400
    if len(text) > 2000:
        return jsonify({'error': '文本过长，请控制在 2000 字以内'}), 400

    result = predict_all_models(text, model_type=model_type)
    if result is None:
        return jsonify({
            'error': '没有可用的模型，请先完成模型训练。',
            'label': None,
            'confidence': 0,
            'model_used': model_type,
            'text': text
        }), 500

    result['text'] = text
    return jsonify(result)


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    data = request.get_json() or {}
    texts = data.get('texts', [])
    model_type = data.get('model', 'all')

    if isinstance(texts, str):
        texts = split_reviews_from_text_blob(texts)
    elif isinstance(texts, list):
        texts = [str(item).strip() for item in texts if str(item).strip()]
    else:
        texts = []

    if not texts:
        return jsonify({'error': '请提供有效的文本列表'}), 400

    results = []
    for text in texts[:100]:
        result = predict_all_models(text, model_type=model_type)
        if result is None:
            continue
        results.append({
            'text': text[:160],
            'label': result['label'],
            'confidence': result['confidence'],
            'probability_positive': result['probability_positive']
        })

    return jsonify({
        'results': results,
        'summary': summarize_batch(results),
        'total': len(results)
    })


@app.route('/api/object_analyze', methods=['POST'])
def object_analyze():
    data = request.get_json() or {}
    object_name = str(data.get('object_name', '当前对象')).strip() or '当前对象'
    texts = data.get('texts', [])
    model_type = data.get('model', 'all')

    if isinstance(texts, str):
        cleaned_texts = split_reviews_from_text_blob(texts)
    elif isinstance(texts, list):
        cleaned_texts = [str(item).strip() for item in texts[:100] if str(item).strip()]
    else:
        cleaned_texts = []
        return jsonify({'error': '请提供该对象的评论列表'}), 400

    if not cleaned_texts:
        return jsonify({'error': '有效评论为空'}), 400

    results = []
    positive_texts = []
    negative_texts = []
    for text in cleaned_texts:
        result = predict_all_models(text, model_type=model_type)
        if result is None:
            continue
        results.append({
            'text': text,
            'label': result['label'],
            'confidence': result['confidence'],
            'probability_positive': result['probability_positive']
        })
        if result['label'] == '积极':
            positive_texts.append(text)
        else:
            negative_texts.append(text)

    if not results:
        return jsonify({'error': '没有可用的分析结果'}), 500

    summary = summarize_batch(results)
    if summary['positive_ratio'] >= 0.75:
        conclusion = f"{object_name} 的整体评价较好，积极评论占比较高，用户满意度较强。"
    elif summary['positive_ratio'] >= 0.55:
        conclusion = f"{object_name} 的整体评价偏正向，但仍存在部分需要改进的问题。"
    elif summary['positive_ratio'] >= 0.4:
        conclusion = f"{object_name} 的用户评价存在明显分化，服务和体验稳定性仍需提升。"
    else:
        conclusion = f"{object_name} 的整体评价偏负向，消极评论较多，建议重点排查主要问题。"

    return jsonify({
        'object_name': object_name,
        'summary': summary,
        'conclusion': conclusion,
        'top_positive_words': build_top_terms(positive_texts, 1),
        'top_negative_words': build_top_terms(negative_texts, 0),
        'positive_wordcloud': build_wordcloud_base64(positive_texts, color='Greens'),
        'negative_wordcloud': build_wordcloud_base64(negative_texts, color='Reds'),
        'results': results
    })


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'device': str(DEVICE),
        'models': {
            'svm': svm_model is not None,
            'textcnn': textcnn_model is not None,
            'bilstm': bilstm_model is not None,
            'bert': bert_predictor is not None,
        }
    })


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='中文情感分析 Web 服务')
    parser.add_argument('--port', type=int, default=5000, help='服务端口')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='服务地址')
    parser.add_argument('--debug', action='store_true', help='调试模式')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("Step 6: Web 服务启动")
    print("=" * 60)

    load_models()

    print(f"\n启动 Web 服务: http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止服务\n")

    app.run(host=args.host, port=args.port, debug=args.debug)
