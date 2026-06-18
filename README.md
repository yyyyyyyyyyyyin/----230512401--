# 基于自然语言处理的中文情感分析系统

## 项目概述

本项目实现了一套完整的中文情感分析流水线，从文本预处理到模型部署，涵盖传统机器学习、深度学习和预训练语言模型等多种方法。

## 项目结构

```text
综合课程设计/
├── main.py                      # 主程序入口
├── requirements.txt             # 依赖清单
├── README.md                    # 项目文档
│
├── data/                        # 数据目录
│   ├── ChnSentiCorp_htl_all.csv # 真实数据集
│   ├── train.csv                # 训练集
│   ├── val.csv                  # 验证集
│   ├── test.csv                 # 测试集
│   ├── README_REAL_DATA.txt     # 真实数据说明
│   └── stopwords/
│       └── stopwords.txt
│
├── preprocessing/               # 预处理模块
│   └── text_preprocessing.py
├── traditional_ml/              # 传统机器学习模块
│   └── models.py
├── deep_learning/               # 深度学习模块
│   ├── models.py
│   └── bert_model.py
├── evaluation/                  # 评估模块
│   └── evaluation.py
├── web/                         # Web 服务
│   └── app.py
└── models/                      # 训练输出
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整流程

```bash
python main.py --all
```

### 3. 分步运行

```bash
python main.py --step 1   # 数据预处理
python main.py --step 2   # 传统ML模型
python main.py --step 3   # 深度学习模型
python main.py --step 4   # BERT模型（需要GPU）
python main.py --step 5   # 模型对比评估
```

### 4. 启动 Web 服务

```bash
python main.py --web
```

默认访问地址：`http://127.0.0.1:5000`

## 功能模块

| 模块 | 文件 | 说明 |
|------|------|------|
| 数据预处理 | `preprocessing/text_preprocessing.py` | 分词、停用词过滤、文本清洗、数据划分 |
| 传统ML | `traditional_ml/models.py` | TF-IDF + SVM / NB / LR |
| 深度学习 | `deep_learning/models.py` | TextCNN、BiLSTM |
| BERT | `deep_learning/bert_model.py` | `bert-base-chinese` 微调 |
| 评估可视化 | `evaluation/evaluation.py` | 混淆矩阵、词云、性能对比 |
| Web 服务 | `web/app.py` | Flask REST API |

## 数据说明

项目现已移除模拟数据逻辑，训练与评估只使用真实数据集。

数据加载优先级如下：

1. 本地真实数据文件
2. Hugging Face 上的 ChnSentiCorp

默认支持的本地文件名：

- `data/real_reviews.csv`
- `data/chnsenticorp.csv`
- `data/ChnSentiCorp.csv`
- `data/ChnSentiCorp_htl_all.csv`

数据文件至少需要包含：

- 文本列：`text` / `sentence` / `review` / `reviews` / `content` / `comment`
- 标签列：`label` / `labels` / `sentiment` / `polarity`

标签值必须为：

- `0` 表示消极
- `1` 表示积极

如果本地真实数据不存在，程序会尝试联网加载 Hugging Face 数据集；若当前环境无法联网或远程加载失败，流程会直接报错，不再回退到模拟数据。

## API 接口

### 情感预测

```http
POST /api/predict
Content-Type: application/json

{
  "text": "这家酒店服务非常好！",
  "model": "all"
}
```

### 批量预测

```http
POST /api/batch_predict
Content-Type: application/json

{
  "texts": ["评论1", "评论2"],
  "model": "all"
}
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- transformers
- jieba
- scikit-learn
- Flask
- 内存建议 8GB+
- GPU 可选，用于深度学习和 BERT 训练
