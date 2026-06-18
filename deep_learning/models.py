"""
深度学习模型模块 - TextCNN / LSTM
基于预训练词向量或随机初始化embedding
"""
import os
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] 使用设备: {DEVICE}")


# ==================== 数据集类 ====================
class SentimentDataset(Dataset):
    """情感分析数据集"""

    def __init__(self, texts, labels, vocab, max_len=100):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = text.split() if isinstance(text, str) else text
        seq = [self.vocab.get(w, self.vocab['<UNK>']) for w in tokens]
        seq = seq[:self.max_len] + [self.vocab['<PAD>']] * max(0, self.max_len - len(seq))
        return torch.tensor(seq, dtype=torch.long), torch.tensor(
            self.labels[idx], dtype=torch.float
        )


# ==================== 模型定义 ====================
class TextCNN(nn.Module):
    """
    TextCNN模型
    Kim (2014): Convolutional Neural Networks for Sentence Classification
    """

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
        # x: (batch, seq_len)
        x = self.embedding(x)                # (batch, seq_len, embed_dim)
        x = x.permute(0, 2, 1)               # (batch, embed_dim, seq_len)

        conv_outputs = []
        for conv in self.convs:
            c = F.relu(conv(x))               # (batch, num_filters, *)
            c = F.max_pool1d(c, c.size(2)).squeeze(2)  # (batch, num_filters)
            conv_outputs.append(c)

        x = torch.cat(conv_outputs, dim=1)  # (batch, num_filters * len(filter_sizes))
        x = self.dropout(x)
        logits = self.fc(x)
        return logits.squeeze(1)


class BiLSTM(nn.Module):
    """
    双向LSTM模型
    """

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128,
                 num_layers=2, dropout=0.5, num_classes=1, bidirectional=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embedding(x)                # (batch, seq_len, embed_dim)
        lstm_out, (hidden, _) = self.lstm(x)  # lstm_out: (batch, seq_len, hidden*2)

        # 取最后时刻的hidden state
        # hidden: (num_layers*directions, batch, hidden)
        if self.lstm.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (batch, hidden*2)
        else:
            hidden = hidden[-1]  # (batch, hidden)

        hidden = self.dropout(hidden)
        logits = self.fc(hidden)
        return logits.squeeze(1)


# ==================== 训练器 ====================
class Trainer:
    """深度学习模型训练器"""

    def __init__(self, model, model_name="Model", lr=1e-3, epochs=10, batch_size=64):
        self.model = model.to(DEVICE)
        self.model_name = model_name
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', patience=3, factor=0.5)
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            self.optimizer.zero_grad()
            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)

    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0
        all_preds, all_probs, all_labels = [], [], []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                total_loss += loss.item()
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long().cpu().numpy()
                all_preds.extend(preds)
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(batch_y.long().cpu().numpy())

        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)

        val_loss = total_loss / len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average='binary')
        val_auc = roc_auc_score(all_labels, all_probs)

        return {
            'loss': val_loss, 'acc': val_acc,
            'f1': val_f1, 'auc': val_auc,
            'preds': all_preds, 'probs': all_probs, 'labels': all_labels
        }

    def fit(self, train_loader, val_loader):
        print(f"\n{'=' * 55}")
        print(f"训练模型: {self.model_name}")
        print(f"{'=' * 55}")
        print(f"  设备: {DEVICE}")
        print(f"  训练轮次: {self.epochs}")
        print(f"  批次大小: {self.batch_size}")
        print(f"  学习率: {self.lr}")
        print("-" * 55)

        best_f1 = 0
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            start_time = time.time()
            train_loss = self.train_epoch(train_loader)
            metrics = self.evaluate(val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(metrics['loss'])
            self.history['val_acc'].append(metrics['acc'])
            self.history['val_f1'].append(metrics['f1'])

            self.scheduler.step(metrics['f1'])
            elapsed = time.time() - start_time

            print(f"  Epoch {epoch+1:2d}/{self.epochs} | "
                  f"Loss: {train_loss:.4f}/{metrics['loss']:.4f} | "
                  f"Acc: {metrics['acc']:.4f} | "
                  f"F1: {metrics['f1']:.4f} | "
                  f"AUC: {metrics['auc']:.4f} | "
                  f"{elapsed:.1f}s")

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_state = {k: v.cpu().clone() if hasattr(v, 'cpu') else v
                              for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 6:
                    print(f"  [早停] 验证F1连续6轮未提升，停止训练")
                    break

        # 恢复最佳模型
        if best_state:
            self.model.load_state_dict(best_state)
            self.model.to(DEVICE)

        print(f"\n  最佳验证F1: {best_f1:.4f}")
        return self.history

    def predict(self, test_loader):
        self.model.eval()
        all_probs, all_preds = [], []
        with torch.no_grad():
            for batch_x, _ in test_loader:
                batch_x = batch_x.to(DEVICE)
                logits = self.model(batch_x)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
        return np.array(all_probs), np.array(all_preds)

    def save(self, path):
        torch.save({
            'model_state': self.model.state_dict(),
            'model_name': self.model_name,
            'history': self.history,
        }, path)
        print(f"[OK] 模型已保存: {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(checkpoint['model_state'])
        self.history = checkpoint.get('history', {})
        print(f"[OK] 模型已加载: {path}")


# ==================== 训练流程 ====================
def train_deep_models(X_train_text, X_val_text, X_test_text,
                      y_train, y_val, y_test, vocab, max_len=100):
    """训练所有深度学习模型"""

    # 创建数据集
    train_ds = SentimentDataset(X_train_text, y_train, vocab, max_len)
    val_ds = SentimentDataset(X_val_text, y_val, vocab, max_len)
    test_ds = SentimentDataset(X_test_text, y_test, vocab, max_len)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    vocab_size = len(vocab)
    results = []

    # ---- TextCNN ----
    print("\n" + "=" * 60)
    print("Step 3: 深度学习模型训练 (TextCNN / LSTM)")
    print("=" * 60)

    textcnn = TextCNN(vocab_size, embed_dim=128, num_filters=128,
                      filter_sizes=(2, 3, 4, 5), dropout=0.5)
    trainer_cnn = Trainer(textcnn, "TextCNN", lr=1e-3, epochs=15)
    trainer_cnn.fit(train_loader, val_loader)

    # 测试集评估
    metrics_cnn = trainer_cnn.evaluate(test_loader)
    print(f"\n  TextCNN 测试集 -> Acc: {metrics_cnn['acc']:.4f} | "
          f"F1: {metrics_cnn['f1']:.4f} | AUC: {metrics_cnn['auc']:.4f}")

    # 绘制训练曲线
    plot_training_curve(trainer_cnn.history, "TextCNN")
    plot_confusion_matrix_simple(metrics_cnn['labels'], metrics_cnn['preds'], "TextCNN")
    plot_roc_curve_simple(metrics_cnn['labels'], metrics_cnn['probs'], "TextCNN")

    cnn_save_path = os.path.join(MODELS_DIR, 'textcnn.pt')
    trainer_cnn.save(cnn_save_path)
    results.append({
        'model': 'TextCNN',
        'accuracy': metrics_cnn['acc'],
        'precision': precision_score(metrics_cnn['labels'], metrics_cnn['preds'], average='binary'),
        'recall': recall_score(metrics_cnn['labels'], metrics_cnn['preds'], average='binary'),
        'f1': metrics_cnn['f1'],
        'auc': metrics_cnn['auc'],
    })

    # ---- BiLSTM ----
    lstm = BiLSTM(vocab_size, embed_dim=128, hidden_dim=128,
                  num_layers=2, dropout=0.5, bidirectional=True)
    trainer_lstm = Trainer(lstm, "BiLSTM", lr=1e-3, epochs=15)
    trainer_lstm.fit(train_loader, val_loader)

    metrics_lstm = trainer_lstm.evaluate(test_loader)
    print(f"\n  BiLSTM 测试集 -> Acc: {metrics_lstm['acc']:.4f} | "
          f"F1: {metrics_lstm['f1']:.4f} | AUC: {metrics_lstm['auc']:.4f}")

    plot_training_curve(trainer_lstm.history, "BiLSTM")
    plot_confusion_matrix_simple(metrics_lstm['labels'], metrics_lstm['preds'], "BiLSTM")
    plot_roc_curve_simple(metrics_lstm['labels'], metrics_lstm['probs'], "BiLSTM")

    lstm_save_path = os.path.join(MODELS_DIR, 'bilstm.pt')
    trainer_lstm.save(lstm_save_path)
    results.append({
        'model': 'BiLSTM',
        'accuracy': metrics_lstm['acc'],
        'precision': precision_score(metrics_lstm['labels'], metrics_lstm['preds'], average='binary'),
        'recall': recall_score(metrics_lstm['labels'], metrics_lstm['preds'], average='binary'),
        'f1': metrics_lstm['f1'],
        'auc': metrics_lstm['auc'],
    })

    # 保存结果
    import pandas as pd
    results_df = pd.DataFrame(results)
    results_path = os.path.join(MODELS_DIR, 'deep_learning_results.csv')
    results_df.to_csv(results_path, index=False)

    print(f"\n{'=' * 60}")
    print("深度学习模型训练完成！")
    print(f"{'=' * 60}")
    print(results_df.to_string(index=False))

    return results, trainer_cnn, trainer_lstm


# ==================== 可视化辅助函数 ====================
def plot_training_curve(history, model_name):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_title(f'{model_name} - Loss Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['val_acc'], label='Val Acc', marker='o', color='green')
    axes[1].plot(history['val_f1'], label='Val F1', marker='s', color='orange')
    axes[1].set_title(f'{model_name} - Validation Metrics')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f'{model_name.lower()}_training_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"[OK] 训练曲线已保存: {path}")
    plt.close()


def plot_confusion_matrix_simple(y_true, y_pred, model_name):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f'{model_name.lower()}_cm.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"[OK] 混淆矩阵已保存: {path}")
    plt.close()


def plot_roc_curve_simple(y_true, y_prob, model_name):
    """绘制ROC曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} - ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f'{model_name.lower()}_roc.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"[OK] ROC曲线已保存: {path}")
    plt.close()


# ==================== 主函数 ====================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.join(BASE_DIR, '..'))
    from preprocessing.text_preprocessing import (
        generate_synthetic_data, split_data, TextPreprocessor, DATA_DIR
    )

    data_path = os.path.join(DATA_DIR, 'synthetic_reviews.csv')
    df = generate_synthetic_data(n_samples=8000, save_path=data_path)

    preprocessor = TextPreprocessor()
    df['text_processed'] = preprocessor.preprocess(df['text'].tolist())
    preprocessor.build_vocab(df['text_processed'].tolist(), min_freq=2)

    train, val, test = split_data(df)
    vocab = preprocessor.vocab

    print(f"\n词汇表大小: {len(vocab)}")
    print(f"训练/验证/测试: {len(train)}/{len(val)}/{len(test)}")

    train_deep_models(
        train['text_processed'].tolist(),
        val['text_processed'].tolist(),
        test['text_processed'].tolist(),
        train['label'].values,
        val['label'].values,
        test['label'].values,
        vocab, max_len=100
    )
