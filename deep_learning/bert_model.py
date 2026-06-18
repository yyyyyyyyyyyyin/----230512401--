"""
BERT微调模型模块 - 使用bert-base-chinese进行情感分类
"""
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] BERT模块使用设备: {DEVICE}")
LOCAL_BERT_DIR = os.path.join(MODELS_DIR, 'bert-base-chinese')


# ==================== 数据集类 ====================
class BertDataset(Dataset):
    """BERT数据集"""

    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ==================== 训练器 ====================
class BertTrainer:
    """BERT训练器"""

    def __init__(self, model_name='bert-base-chinese', lr=2e-5, epochs=3,
                 batch_size=16, max_len=128, warmup_ratio=0.1):
        self.model_name = model_name
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_len = max_len
        self.warmup_ratio = warmup_ratio

        resolved_model_name = resolve_bert_model_path(model_name)
        print(f"正在加载BERT模型: {resolved_model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(resolved_model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            resolved_model_name, num_labels=2
        )
        self.model.to(DEVICE)

        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    def prepare_data(self, train_texts, train_labels, val_texts, val_labels):
        """准备数据集"""
        self.train_dataset = BertDataset(train_texts, train_labels,
                                         self.tokenizer, self.max_len)
        self.val_dataset = BertDataset(val_texts, val_labels,
                                        self.tokenizer, self.max_len)
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size,
                                        shuffle=True, num_workers=0)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size,
                                      shuffle=False, num_workers=0)

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            self.optimizer.zero_grad()
            outputs = self.model(input_ids=input_ids,
                                  attention_mask=attention_mask,
                                  labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def evaluate(self):
        self.model.eval()
        total_loss = 0
        all_preds, all_probs, all_labels = [], [], []

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)

                outputs = self.model(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     labels=labels)
                loss = outputs.loss
                logits = outputs.logits
                total_loss += loss.item()

                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = torch.argmax(logits, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)

        val_loss = total_loss / len(self.val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds)
        val_auc = roc_auc_score(all_labels, all_probs)

        return {
            'loss': val_loss, 'acc': val_acc,
            'f1': val_f1, 'auc': val_auc,
            'preds': all_preds, 'probs': all_probs, 'labels': all_labels
        }

    def fit(self):
        # 优化器与学习率调度器
        total_steps = len(self.train_loader) * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr, eps=1e-8)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        print(f"\n{'=' * 55}")
        print(f"训练BERT模型 (bert-base-chinese)")
        print(f"{'=' * 55}")
        print(f"  设备: {DEVICE}")
        print(f"  训练轮次: {self.epochs}")
        print(f"  批次大小: {self.batch_size}")
        print(f"  最大长度: {self.max_len}")
        print(f"  学习率: {self.lr}")
        print(f"  Warmup步数: {warmup_steps}/{total_steps}")
        print("-" * 55)

        best_f1 = 0
        best_state = None

        for epoch in range(self.epochs):
            start_time = time.time()
            train_loss = self.train_epoch()
            metrics = self.evaluate()

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(metrics['loss'])
            self.history['val_acc'].append(metrics['acc'])
            self.history['val_f1'].append(metrics['f1'])

            elapsed = time.time() - start_time
            print(f"  Epoch {epoch+1:2d}/{self.epochs} | "
                  f"Loss: {train_loss:.4f}/{metrics['loss']:.4f} | "
                  f"Acc: {metrics['acc']:.4f} | "
                  f"F1: {metrics['f1']:.4f} | "
                  f"AUC: {metrics['auc']:.4f} | "
                  f"{elapsed:.1f}s")

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_state = {k: v.cpu().clone()
                              for k, v in self.model.state_dict().items()}

        # 恢复最佳模型
        if best_state:
            self.model.load_state_dict(best_state)
            self.model.to(DEVICE)

        final_metrics = self.evaluate()
        print(f"\n  最终验证F1: {final_metrics['f1']:.4f} | Acc: {final_metrics['acc']:.4f}")
        return self.history, final_metrics

    def predict(self, texts, batch_size=32):
        """对新文本进行预测"""
        self.model.eval()
        all_probs = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encodings = self.tokenizer(
                batch_texts,
                add_special_tokens=True,
                max_length=self.max_len,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            input_ids = encodings['input_ids'].to(DEVICE)
            attention_mask = encodings['attention_mask'].to(DEVICE)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids,
                                      attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)[:, 1]
                all_probs.extend(probs.cpu().numpy())

        all_probs = np.array(all_probs)
        preds = (all_probs > 0.5).astype(int)
        return preds, all_probs

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"[OK] BERT模型已保存: {path}")

    def load(self, path):
        self.model = BertForSequenceClassification.from_pretrained(path)
        self.tokenizer = BertTokenizer.from_pretrained(path)
        self.model.to(DEVICE)
        print(f"[OK] BERT模型已加载: {path}")


# ==================== 预测函数 ====================
class BertSentimentPredictor:
    """BERT情感预测器"""

    def __init__(self, model_path=None, model_name='bert-base-chinese'):
        if model_path and os.path.exists(model_path):
            print(f"加载已保存的BERT模型: {model_path}")
            self.tokenizer = BertTokenizer.from_pretrained(model_path)
            self.model = BertForSequenceClassification.from_pretrained(model_path)
        else:
            resolved_model_name = resolve_bert_model_path(model_name)
            print(f"加载预训练BERT: {resolved_model_name}")
            self.tokenizer = BertTokenizer.from_pretrained(resolved_model_name)
            self.model = BertForSequenceClassification.from_pretrained(
                resolved_model_name, num_labels=2
            )
        self.model.to(DEVICE)
        self.model.eval()

    def predict(self, text, max_len=128):
        self.model.eval()
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(DEVICE)
        attention_mask = encoding['attention_mask'].to(DEVICE)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            pred = torch.argmax(probs).item()
            prob_neg = probs[0].item()
            prob_pos = probs[1].item()

        label_map = {0: '消极', 1: '积极'}
        return {
            'label': label_map[pred],
            'label_id': pred,
            'confidence': max(prob_neg, prob_pos),
            'probabilities': {'消极': round(prob_neg, 4), '积极': round(prob_pos, 4)}
        }


def resolve_bert_model_path(model_name):
    """优先使用本地BERT目录，离线环境下更稳定。"""
    if model_name == 'bert-base-chinese' and os.path.isdir(LOCAL_BERT_DIR):
        return LOCAL_BERT_DIR
    return model_name


def evaluate_saved_bert(model_path, texts, labels, batch_size=32, max_len=128):
    """评估已保存的BERT模型并返回测试集指标。"""
    predictor = BertSentimentPredictor(model_path=model_path)
    dataset = BertDataset(texts, labels, predictor.tokenizer, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds, all_probs, all_labels = [], [], []
    predictor.model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            batch_labels = batch['labels'].numpy()

            outputs = predictor.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch_labels)

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    return {
        'acc': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'auc': roc_auc_score(all_labels, all_probs),
        'preds': all_preds,
        'probs': all_probs,
        'labels': all_labels,
    }


# ==================== 可视化 ====================
def plot_bert_training_curve(history, save_path=None):
    """绘制BERT训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['train_loss'], 'b-o', label='Train Loss')
    axes[0].plot(history['val_loss'], 'r-s', label='Val Loss')
    axes[0].set_title('BERT - Loss Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['val_acc'], 'g-o', label='Val Acc')
    axes[1].plot(history['val_f1'], 'orange', marker='s', label='Val F1')
    axes[1].set_title('BERT - Validation Metrics')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] BERT训练曲线已保存: {save_path}")
    plt.close()


# ==================== 主函数 ====================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.join(BASE_DIR, '..'))
    from preprocessing.text_preprocessing import (
        generate_synthetic_data, split_data, DATA_DIR
    )

    print("\n" + "=" * 60)
    print("Step 3.5: BERT微调模型训练")
    print("=" * 60)
    print("提示: BERT模型较大，训练可能需要较长时间（GPU推荐)")
    print("首次运行会下载bert-base-chinese模型...")

    data_path = os.path.join(DATA_DIR, 'synthetic_reviews.csv')
    df = generate_synthetic_data(n_samples=8000, save_path=data_path)

    # 由于是模拟数据，BERT训练用较小规模演示
    # 实际使用时请替换为真实数据集
    train, val, test = split_data(df)

    print(f"\n数据集: 训练={len(train)} | 验证={len(val)} | 测试={len(test)}")

    # 使用较小的参数演示（正式训练请增大epochs和batch_size）
    trainer = BertTrainer(
        model_name='bert-base-chinese',
        lr=2e-5,
        epochs=2,       # 演示用，正式训练建议3-5
        batch_size=16,
        max_len=128,
        warmup_ratio=0.1
    )

    trainer.prepare_data(
        train['text'].tolist(), train['label'].values,
        val['text'].tolist(), val['label'].values
    )

    history, final_metrics = trainer.fit()

    # 保存模型
    bert_save_path = os.path.join(MODELS_DIR, 'bert_sentiment')
    trainer.save(bert_save_path)

    # 测试集评估
    print("\n在测试集上评估...")
    test_dataset = BertDataset(test['text'].tolist(), test['label'].values,
                               trainer.tokenizer, 128)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    all_preds, all_probs, all_labels = [], [], []
    trainer.model.eval()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels']

            outputs = trainer.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    test_acc = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds)
    test_auc = roc_auc_score(all_labels, all_probs)

    print(f"\n{'=' * 55}")
    print(f"BERT 测试集性能:")
    print(f"  准确率: {test_acc:.4f}")
    print(f"  F1分数: {test_f1:.4f}")
    print(f"  AUC: {test_auc:.4f}")
    print(f"{'=' * 55}")

    # 保存结果
    results = [{
        'model': 'BERT-base-Chinese',
        'accuracy': test_acc,
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': test_f1,
        'auc': test_auc,
    }]
    results_df = pd.DataFrame(results)
    results_path = os.path.join(MODELS_DIR, 'bert_results.csv')
    results_df.to_csv(results_path, index=False)

    # 绘制训练曲线
    plot_bert_training_curve(history,
        os.path.join(MODELS_DIR, 'bert_training_curve.png'))

    print("\nBERT模型训练完成！")
