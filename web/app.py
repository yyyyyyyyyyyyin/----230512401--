"""
Web服务模块 - Flask REST API + 前端页面
支持在线文本情感预测
"""
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template_string, Response
from flask_cors import CORS

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
PREPROCESS_DIR = os.path.join(PROJECT_DIR, 'preprocessing')

import sys
sys.path.insert(0, PREPROCESS_DIR)

# ==================== Flask应用 ====================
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


# ==================== 模型加载 ====================
def load_models():
    """加载所有已训练的模型"""
    global textcnn_model, bilstm_model, tfidf_vectorizer, svm_model, bert_predictor, preprocessor

    print("[INFO] 正在加载模型...")

    # 加载预处理模块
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
        print(f"[警告] 预处理器加载失败: {e}")

    # 加载传统ML模型
    try:
        import joblib
        svm_path = os.path.join(MODELS_DIR, 'SVM_(TF-IDF).pkl')
        tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
        if os.path.exists(svm_path):
            with open(svm_path, 'rb') as f:
                svm_data = pickle.load(f)
            svm_model = svm_data.get('model')
            print(f"[OK] SVM模型加载完成")
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'rb') as f:
                tfidf_data = pickle.load(f)
            tfidf_vectorizer = tfidf_data.get('tfidf')
    except Exception as e:
        print(f"[警告] 传统模型加载失败: {e}")

    # 加载TextCNN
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
        if os.path.exists(textcnn_path):
            vocab_size = len(preprocessor.vocab) if preprocessor else 5000
            textcnn_model = TextCNN(vocab_size)
            checkpoint = torch.load(textcnn_path, map_location=DEVICE, weights_only=False)
            textcnn_model.load_state_dict(checkpoint['model_state'])
            textcnn_model.to(DEVICE)
            textcnn_model.eval()
            print("[OK] TextCNN模型加载完成")
    except Exception as e:
        print(f"[警告] TextCNN模型加载失败: {e}")

    # 加载BiLSTM
    try:
        class BiLSTM(nn.Module):
            def __init__(self, vocab_size, embed_dim=128, hidden_dim=128,
                         num_layers=2, dropout=0.5, num_classes=1, bidirectional=True):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                                   batch_first=True, bidirectional=bidirectional,
                                   dropout=dropout if num_layers > 1 else 0)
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
        if os.path.exists(bilstm_path):
            vocab_size = len(preprocessor.vocab) if preprocessor else 5000
            bilstm_model = BiLSTM(vocab_size)
            checkpoint = torch.load(bilstm_path, map_location=DEVICE, weights_only=False)
            bilstm_model.load_state_dict(checkpoint['model_state'])
            bilstm_model.to(DEVICE)
            bilstm_model.eval()
            print("[OK] BiLSTM模型加载完成")
    except Exception as e:
        print(f"[警告] BiLSTM模型加载失败: {e}")

    # 加载BERT
    try:
        bert_path = os.path.join(MODELS_DIR, 'bert_sentiment')
        if os.path.isdir(bert_path):
            from deep_learning.bert_model import BertSentimentPredictor
            bert_predictor = BertSentimentPredictor(model_path=bert_path)
            print("[OK] BERT模型加载完成")
    except Exception as e:
        print(f"[警告] BERT模型加载失败: {e}")

    print(f"[INFO] 模型加载完成，当前设备: {DEVICE}")


# ==================== 预测函数 ====================
def predict_svm(text):
    """SVM预测"""
    if svm_model is None or tfidf_vectorizer is None:
        return None, None, "模型未加载"
    try:
        import text_preprocessing
        clean_text_str = text_preprocessing.clean_text(text)
        words = text_preprocessing.tokenize_and_filter(clean_text_str, preprocessor.stopwords)
        processed_text = ' '.join(words)
        X = tfidf_vectorizer.transform([processed_text])
        pred = svm_model.predict(X)[0]
        if hasattr(svm_model, 'predict_proba'):
            prob = svm_model.predict_proba(X)[0][1]
        elif hasattr(svm_model, 'decision_function'):
            score = float(svm_model.decision_function(X)[0])
            prob = 1.0 / (1.0 + np.exp(-score))
        else:
            prob = float(pred)
        return int(pred), float(prob), None
    except Exception as e:
        return None, None, str(e)


def predict_textcnn(text):
    """TextCNN预测"""
    if textcnn_model is None:
        return None, None, "模型未加载"
    try:
        import text_preprocessing
        clean_text_str = text_preprocessing.clean_text(text)
        words = text_preprocessing.tokenize_and_filter(clean_text_str, preprocessor.stopwords)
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
    """BiLSTM预测"""
    if bilstm_model is None:
        return None, None, "模型未加载"
    try:
        import text_preprocessing
        clean_text_str = text_preprocessing.clean_text(text)
        words = text_preprocessing.tokenize_and_filter(clean_text_str, preprocessor.stopwords)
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
    """BERT预测"""
    if bert_predictor is None:
        return None, None, "模型未加载"
    try:
        result = bert_predictor.predict(text)
        return int(result['label_id']), float(result['probabilities']['积极']), None
    except Exception as e:
        return None, None, str(e)


def predict_bilstm_ensemble(text):
    """集成预测（使用所有可用模型）"""
    results = []

    pred, prob, err = predict_svm(text)
    if pred is not None:
        results.append({'model': 'SVM (TF-IDF)', 'pred': pred, 'prob': prob})

    pred, prob, err = predict_textcnn(text)
    if pred is not None:
        results.append({'model': 'TextCNN', 'pred': pred, 'prob': prob})

    pred, prob, err = predict_bilstm(text)
    if pred is not None:
        results.append({'model': 'BiLSTM', 'pred': pred, 'prob': prob})

    pred, prob, err = predict_bert(text)
    if pred is not None:
        results.append({'model': 'BERT', 'pred': pred, 'prob': prob})

    if not results:
        return None, None, "没有可用的模型"

    # 投票集成
    avg_prob = np.mean([r['prob'] for r in results])
    ensemble_pred = 1 if avg_prob > 0.5 else 0

    return ensemble_pred, float(avg_prob), None


# ==================== HTML模板 ====================
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>中文情感分析系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 900px;
            width: 100%;
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px 40px;
            text-align: center;
        }
        .header h1 { font-size: 28px; margin-bottom: 8px; }
        .header p { font-size: 14px; opacity: 0.9; }
        .content { padding: 30px 40px; }
        .input-section { margin-bottom: 25px; }
        .input-section label {
            display: block;
            font-weight: 600;
            margin-bottom: 10px;
            color: #333;
            font-size: 15px;
        }
        textarea {
            width: 100%;
            height: 120px;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 12px;
            font-size: 15px;
            resize: vertical;
            transition: border-color 0.3s;
            font-family: inherit;
            line-height: 1.6;
        }
        textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        .model-select {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }
        .model-select label {
            display: flex;
            align-items: center;
            padding: 8px 16px;
            background: #f5f5f5;
            border-radius: 20px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s;
            border: 2px solid transparent;
        }
        .model-select input[type="radio"] { margin-right: 6px; accent-color: #667eea; }
        .model-select label:has(input:checked) {
            background: linear-gradient(135deg, #667eea22, #764ba222);
            border-color: #667eea;
            color: #667eea;
        }
        .btn {
            width: 100%;
            padding: 14px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:active { transform: translateY(0); }
        .result-section { margin-top: 25px; display: none; }
        .result-card {
            background: #f8f9fa;
            border-radius: 16px;
            padding: 25px;
            animation: fadeIn 0.5s ease;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-header { display: flex; align-items: center; gap: 15px; margin-bottom: 20px; }
        .sentiment-badge {
            padding: 10px 24px;
            border-radius: 30px;
            font-size: 20px;
            font-weight: 700;
            color: white;
        }
        .sentiment-positive { background: linear-gradient(135deg, #00b894, #00cec9); }
        .sentiment-negative { background: linear-gradient(135deg, #d63031, #e17055); }
        .confidence { font-size: 14px; color: #666; }
        .model-results { margin-top: 15px; }
        .model-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 0;
            border-bottom: 1px solid #e0e0e0;
        }
        .model-item:last-child { border-bottom: none; }
        .model-name { font-size: 14px; color: #333; }
        .model-prob {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .prob-bar-bg {
            width: 100px;
            height: 8px;
            background: #e0e0e0;
            border-radius: 4px;
            overflow: hidden;
        }
        .prob-bar {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }
        .prob-pos { background: linear-gradient(90deg, #00b894, #00cec9); }
        .prob-neg { background: linear-gradient(90deg, #d63031, #e17055); }
        .prob-text { font-size: 13px; color: #666; min-width: 40px; text-align: right; }
        .error-msg {
            background: #fff3f3;
            border: 1px solid #ffcdd2;
            color: #c62828;
            padding: 15px;
            border-radius: 12px;
            margin-top: 15px;
        }
        .tips {
            background: #f0f4ff;
            border-radius: 12px;
            padding: 15px;
            margin-top: 20px;
            font-size: 13px;
            color: #555;
        }
        .tips strong { color: #667eea; }
        .loading {
            text-align: center;
            padding: 20px;
            color: #666;
            display: none;
        }
        .spinner {
            border: 3px solid #e0e0e0;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .stats-bar {
            display: flex;
            gap: 15px;
            margin-bottom: 20px;
        }
        .stat-item {
            flex: 1;
            background: #f5f5f5;
            padding: 12px;
            border-radius: 10px;
            text-align: center;
        }
        .stat-num { font-size: 22px; font-weight: 700; color: #667eea; }
        .stat-label { font-size: 12px; color: #888; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>中文情感分析系统</h1>
            <p>基于深度学习的智能情感识别 | 支持多模型对比</p>
        </div>
        <div class="content">
            <div class="model-select">
                <label><input type="radio" name="model" value="all" checked> 集成预测 (多模型融合)</label>
                <label><input type="radio" name="model" value="svm"> SVM + TF-IDF</label>
                <label><input type="radio" name="model" value="textcnn"> TextCNN</label>
                <label><input type="radio" name="model" value="bilstm"> BiLSTM</label>
                <label><input type="radio" name="model" value="bert"> BERT</label>
            </div>

            <div class="input-section">
                <label for="textInput">请输入待分析的文本：</label>
                <textarea id="textInput" placeholder="例如：这家酒店的服务非常好，房间干净整洁，推荐大家入住！"></textarea>
            </div>

            <button class="btn" onclick="analyze()">开始分析</button>

            <div class="loading" id="loading">
                <div class="spinner"></div>
                <div>模型推理中...</div>
            </div>

            <div class="result-section" id="resultSection">
                <div class="result-card" id="resultCard"></div>
            </div>

            <div class="tips">
                <strong>使用说明：</strong>输入任意中文评论文本，系统将自动分析情感倾向。<br>
                支持酒店评论、商品评价、电影影评等多种场景。集成预测综合多个模型结果，稳定性更高。
            </div>
        </div>
    </div>

    <script>
        let history = { positive: 0, negative: 0, total: 0 };

        async function analyze() {
            const text = document.getElementById('textInput').value.trim();
            if (!text) {
                alert('请输入待分析的文本！');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultSection').style.display = 'none';

            const model = document.querySelector('input[name="model"]:checked').value;

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: text, model: model })
                });
                const data = await response.json();

                document.getElementById('loading').style.display = 'none';
                document.getElementById('resultSection').style.display = 'block';

                if (data.error) {
                    document.getElementById('resultCard').innerHTML =
                        `<div class="error-msg">错误: ${data.error}</div>`;
                    return;
                }

                // 更新统计
                history.total++;
                if (data.label === '积极') history.positive++;
                else history.negative++;

                renderResult(data);
            } catch (err) {
                document.getElementById('loading').style.display = 'none';
                document.getElementById('resultSection').style.display = 'block';
                document.getElementById('resultCard').innerHTML =
                    `<div class="error-msg">请求失败: ${err.message}</div>`;
            }
        }

        function renderResult(data) {
            const isPositive = data.label === '积极';
            const badgeClass = isPositive ? 'sentiment-positive' : 'sentiment-negative';
            const sentimentIcon = isPositive ? '&#128516;' : '&#128533;';

            let modelsHtml = '';
            if (data.model_results && data.model_results.length > 0) {
                modelsHtml = '<div class="model-results"><div style="font-weight:600;margin-bottom:10px;font-size:14px;">各模型预测结果：</div>';
                for (const r of data.model_results) {
                    const probClass = r.pred === 1 ? 'prob-pos' : 'prob-neg';
                    const probPct = (r.prob * 100).toFixed(1) + '%';
                    modelsHtml += `
                        <div class="model-item">
                            <span class="model-name">${r.model}</span>
                            <div class="model-prob">
                                <div class="prob-bar-bg">
                                    <div class="prob-bar ${probClass}" style="width:${probPct}"></div>
                                </div>
                                <span class="prob-text">${probPct}</span>
                            </div>
                        </div>`;
                }
                modelsHtml += '</div>';
            }

            document.getElementById('resultCard').innerHTML = `
                <div class="result-header">
                    <span class="sentiment-badge ${badgeClass}">${sentimentIcon} ${data.label}</span>
                    <div>
                        <div class="confidence">置信度: <strong>${(data.confidence * 100).toFixed(1)}%</strong></div>
                        <div class="confidence" style="font-size:12px;">模型: ${data.model_used || '集成'}</div>
                    </div>
                </div>
                <div style="font-size:13px;color:#555;margin-bottom:15px;padding:10px;background:white;border-radius:8px;">
                    <strong>原文：</strong>${escapeHtml(data.text)}
                </div>
                ${modelsHtml}
            `;
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        // 支持回车提交
        document.getElementById('textInput').addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && e.ctrlKey) {
                analyze();
            }
        });
    </script>
</body>
</html>
'''


# ==================== API路由 ====================
@app.route('/')
def index():
    """主页"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/predict', methods=['POST'])
def predict():
    """情感预测API"""
    data = request.get_json()
    text = data.get('text', '').strip()
    model_type = data.get('model', 'all')

    if not text:
        return jsonify({'error': '文本不能为空'}), 400

    if len(text) > 2000:
        return jsonify({'error': '文本过长，请控制在2000字以内'}), 400

    # 根据选择的模型进行预测
    model_results = []

    if model_type in ['all', 'svm']:
        pred, prob, err = predict_svm(text)
        if pred is not None:
            model_results.append({
                'model': 'SVM (TF-IDF)',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'textcnn']:
        pred, prob, err = predict_textcnn(text)
        if pred is not None:
            model_results.append({
                'model': 'TextCNN',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'bilstm']:
        pred, prob, err = predict_bilstm(text)
        if pred is not None:
            model_results.append({
                'model': 'BiLSTM',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if model_type in ['all', 'bert']:
        pred, prob, err = predict_bert(text)
        if pred is not None:
            model_results.append({
                'model': 'BERT',
                'pred': pred,
                'prob': prob,
                'label': '积极' if pred == 1 else '消极'
            })

    if not model_results:
        return jsonify({
            'error': '没有可用的模型。请先训练模型（运行 main.py）。',
            'label': None,
            'confidence': 0,
            'model_used': model_type,
            'text': text
        })

    if model_type == 'all':
        # 集成预测
        avg_prob = np.mean([r['prob'] for r in model_results])
        ensemble_pred = 1 if avg_prob > 0.5 else 0
        label = '积极' if ensemble_pred == 1 else '消极'
        confidence = max(avg_prob, 1 - avg_prob)

        return jsonify({
            'label': label,
            'confidence': round(float(confidence), 4),
            'model_used': '集成预测',
            'model_results': model_results,
            'text': text
        })
    else:
        result = model_results[0]
        return jsonify({
            'label': result['label'],
            'confidence': round(float(max(result['prob'], 1 - result['prob'])), 4),
            'model_used': result['model'],
            'model_results': model_results,
            'text': text
        })


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """批量预测API"""
    data = request.get_json()
    texts = data.get('texts', [])
    model_type = data.get('model', 'all')

    if not texts or not isinstance(texts, list):
        return jsonify({'error': '请提供有效的文本列表'}), 400

    results = []
    for text in texts[:100]:  # 最多100条
        text = text.strip()
        if not text:
            continue

        if model_type == 'all':
            pred, prob, err = predict_bilstm_ensemble(text)
        elif model_type == 'svm':
            pred, prob, err = predict_svm(text)
        elif model_type == 'textcnn':
            pred, prob, err = predict_textcnn(text)
        elif model_type == 'bilstm':
            pred, prob, err = predict_bilstm(text)
        elif model_type == 'bert':
            pred, prob, err = predict_bert(text)
        else:
            pred, prob, err = predict_bilstm_ensemble(text)

        if pred is not None:
            results.append({
                'text': text[:100],
                'label': '积极' if pred == 1 else '消极',
                'confidence': round(float(max(prob, 1 - prob)), 4)
            })

    return jsonify({'results': results, 'total': len(results)})


@app.route('/api/health', methods=['GET'])
def health():
    """健康检查"""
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


# ==================== 主函数 ====================
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='中文情感分析 Web服务')
    parser.add_argument('--port', type=int, default=5000, help='服务端口')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='服务地址')
    parser.add_argument('--debug', action='store_true', help='调试模式')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("Step 6: Web服务启动")
    print("=" * 60)

    # 尝试加载模型
    load_models()

    print(f"\n启动Web服务: http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止服务\n")

    app.run(host=args.host, port=args.port, debug=args.debug)
