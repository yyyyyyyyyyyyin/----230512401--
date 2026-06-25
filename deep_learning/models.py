"""
Deep learning models for Chinese sentiment analysis: TextCNN and BiLSTM.
"""

import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score
from sklearn.metrics import recall_score, roc_auc_score, roc_curve
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from preprocessing.text_preprocessing import (
    DEEP_ALLOW_SINGLE_CHARS,
    DEEP_KEEP_TOKENS,
    build_deep_learning_preprocessor,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

SEED = 42

CONTRASTIVE_SAMPLES = [
    ("虽然价格有点高，但是服务质量让我很满意", 1),
    ("虽然房间不算大，但是很干净，住着舒服", 1),
    ("虽然位置有点偏，但是服务态度特别好", 1),
    ("虽然设施一般，但是前台处理问题很及时", 1),
    ("虽然早餐种类不多，但是味道不错，整体满意", 1),
    ("价格偏贵，不过环境安静，服务周到，还是值得", 1),
    ("房间有点旧，不过卫生很好，服务也很热情", 1),
    ("交通不算方便，但是酒店很干净，体验不错", 1),
    ("虽然等待了一会儿，但是最后安排得很妥当", 1),
    ("虽然不是最便宜的，但是综合体验让我满意", 1),
    ("虽然外观看着一般，但是里面很整洁，服务很好", 1),
    ("虽然位置一般，但是工作人员特别负责，值得推荐", 1),
    ("虽然装修不新，但是床品舒服，休息得很好", 1),
    ("虽然价格实惠，但是房间太脏，完全不满意", 0),
    ("虽然服务员态度还行，但是房间卫生太差", 0),
    ("虽然离景点很近，但是噪音太大，睡不好", 0),
    ("虽然宣传不错，但是实际体验很失望", 0),
    ("虽然有早餐，但是种类太少而且不新鲜", 0),
    ("虽然前台解释很多，但是问题一直没有解决", 0),
    ("环境看起来还可以，不过房间味道很重", 0),
    ("价格不算高，不过服务太慢，体验很差", 0),
    ("虽然位置方便，但是隔音很差，完全不推荐", 0),
    ("虽然图片很好看，但是实际房间特别旧", 0),
    ("虽然说是四星，但是卫生和服务都不达标", 0),
    ("虽然入住快，但是房间潮湿发霉，很失望", 0),
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=100):
        self.texts = list(texts)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = text.split() if isinstance(text, str) else list(text)
        # 词转ID，未知词映射<UNK>
        seq = [self.vocab.get(w, self.vocab["<UNK>"]) for w in tokens]
        # 截断+填充到统一长度max_len=100，不足补<PAD>
        seq = seq[: self.max_len] + [self.vocab["<PAD>"]] * max(0, self.max_len - len(seq))
        return torch.tensor(seq, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float32)


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        num_filters=128,
        filter_sizes=(2, 3, 4, 5),
        dropout=0.4,
        num_classes=1,
    ):
        super().__init__()
         # 嵌入层：数字ID转稠密词向量，查表将词语 ID 转为 256 维词向量
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(0.15)
        # 2/3/4/5 长度卷积核，捕捉不同长度短语（“隔音差”“服务很满意”）
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, fs, padding=fs // 2) for fs in filter_sizes]
        )
        self.dropout = nn.Dropout(dropout)
       
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.embedding_dropout(x)
        x = x.permute(0, 2, 1)
        conv_outputs = []
        for conv in self.convs:
            c = F.gelu(conv(x)) # 卷积+激活
            c = F.max_pool1d(c, c.size(2)).squeeze(2)   # 全局最大池化，每个卷积窗口只保留最强情感特征
            conv_outputs.append(c)
        x = torch.cat(conv_outputs, dim=1) # 拼接所有卷积核特征
        x = self.dropout(x)
        return self.fc(x).squeeze(1)


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        hidden_dim=160,
        num_layers=2,
        dropout=0.35,
        num_classes=1,
        bidirectional=True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(0.15)
        # 双层双向LSTM
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # 自注意力层：计算每个词语重要权重
        self.attention = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.embedding_dropout(x)
        lstm_out, _ = self.lstm(x)
        # 注意力权重计算
        attn_scores = self.attention(lstm_out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        context = self.dropout(context)
        return self.fc(context).squeeze(1)


class Trainer:
    def __init__(
        self,
        model,
        model_name="Model",
        lr=1e-3,
        epochs=10,
        batch_size=64,
        pos_weight=None,
        decision_threshold=0.5,
    ):
        self.model = model.to(DEVICE)
        self.model_name = model_name
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.decision_threshold = decision_threshold

        loss_pos_weight = None
        if pos_weight is not None:
            loss_pos_weight = torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=loss_pos_weight)
        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="max", patience=2, factor=0.5)
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
            "val_auc": [],
        }

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            self.optimizer.zero_grad()
            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=3.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / max(1, len(train_loader))

    def evaluate(self, data_loader):
        self.model.eval()
        total_loss = 0.0
        all_preds, all_probs, all_labels = [], [], []

        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                probs = torch.sigmoid(logits)
                preds = (probs > self.decision_threshold).long().cpu().numpy()
                total_loss += loss.item()
                all_preds.extend(preds)
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(batch_y.long().cpu().numpy())

        all_preds = np.asarray(all_preds)
        all_probs = np.asarray(all_probs)
        all_labels = np.asarray(all_labels)

        val_auc = 0.5
        if len(np.unique(all_labels)) > 1:
            val_auc = roc_auc_score(all_labels, all_probs)

        return {
            "loss": total_loss / max(1, len(data_loader)),
            "acc": accuracy_score(all_labels, all_preds),
            "f1": f1_score(all_labels, all_preds, average="binary"),
            "auc": val_auc,
            "preds": all_preds,
            "probs": all_probs,
            "labels": all_labels,
        }

    def fit(self, train_loader, val_loader):
        print("\n" + "=" * 55)
        print(f"Training model: {self.model_name}")
        print("=" * 55)
        print(f"  Device: {DEVICE}")
        print(f"  Epochs: {self.epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Learning rate: {self.lr}")
        print(f"  Threshold: {self.decision_threshold}")
        print("-" * 55)

        best_f1 = 0.0
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            start_time = time.time()
            train_loss = self.train_epoch(train_loader)
            metrics = self.evaluate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(metrics["loss"])
            self.history["val_acc"].append(metrics["acc"])
            self.history["val_f1"].append(metrics["f1"])
            self.history["val_auc"].append(metrics["auc"])

            self.scheduler.step(metrics["f1"])
            elapsed = time.time() - start_time

            print(
                f"  Epoch {epoch + 1:2d}/{self.epochs} | "
                f"Loss: {train_loss:.4f}/{metrics['loss']:.4f} | "
                f"Acc: {metrics['acc']:.4f} | F1: {metrics['f1']:.4f} | "
                f"AUC: {metrics['auc']:.4f} | {elapsed:.1f}s"
            )

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    print("  [Early Stop] Validation F1 did not improve for 5 epochs.")
                    break

        if best_state:
            self.model.load_state_dict(best_state)
            self.model.to(DEVICE)

        print(f"\n  Best validation F1: {best_f1:.4f}")
        return self.history

    def save(self, path, metadata=None):
        payload = {
            "model_state": self.model.state_dict(),
            "model_name": self.model_name,
            "history": self.history,
            "metadata": metadata or {},
        }
        torch.save(payload, path)
        print(f"[OK] Model saved: {path}")


def build_augmented_corpus(train_texts, train_labels, deep_preprocessor):
    augmented_texts = list(train_texts)
    augmented_labels = list(map(int, train_labels))

    contrastive_texts = [text for text, _ in CONTRASTIVE_SAMPLES]
    contrastive_labels = [label for _, label in CONTRASTIVE_SAMPLES]
    processed_samples = deep_preprocessor.preprocess(contrastive_texts)

    for text, label in zip(processed_samples, contrastive_labels):
        if text:
            augmented_texts.append(text)
            augmented_labels.append(label)

    return augmented_texts, np.asarray(augmented_labels, dtype=np.int64)


def compute_pos_weight(labels):
    labels = np.asarray(labels)
    pos_count = max(1, int((labels == 1).sum()))
    neg_count = max(1, int((labels == 0).sum()))
    return neg_count / pos_count


def train_deep_models( # 原始文本列表
    X_train_text,
    X_val_text,
    X_test_text,
    y_train, # 对应情感标签 0/1
    y_val,
    y_test,
    vocab=None,
    max_len=100,
):
    """Train TextCNN and BiLSTM with deep-learning-specific preprocessing."""
    set_seed()

    # 深度学习专用预处理器，批量执行清洗、jieba 分词、去停用词，输出分词空格拼接文本
    deep_preprocessor = build_deep_learning_preprocessor(max_features=12000)
    train_processed = deep_preprocessor.preprocess(X_train_text)
    val_processed = deep_preprocessor.preprocess(X_val_text)
    test_processed = deep_preprocessor.preprocess(X_test_text)

    augmented_train_texts, augmented_train_labels = build_augmented_corpus(
        train_processed, y_train, deep_preprocessor
    )
    deep_preprocessor.build_vocab(augmented_train_texts, min_freq=1)
    deep_preprocessor_path = os.path.join(MODELS_DIR, "deep_preprocessor.pkl")
    deep_preprocessor.save(deep_preprocessor_path)
    print(f"[OK] Deep preprocessor saved: {deep_preprocessor_path}")
    print(f"[INFO] Deep vocab size: {deep_preprocessor.vocab_size}")
    print(
        f"[INFO] Added contrastive samples: {len(augmented_train_texts) - len(train_processed)} | "
        f"Keep tokens: {len(DEEP_KEEP_TOKENS)} | Single-char sentiment tokens: {len(DEEP_ALLOW_SINGLE_CHARS)}"
    )
    
    # 自定义数据集，自动完成词语转 ID、序列截断填充
    train_ds = SentimentDataset(augmented_train_texts, augmented_train_labels, deep_preprocessor.vocab, max_len)
    val_ds = SentimentDataset(val_processed, y_val, deep_preprocessor.vocab, max_len)
    test_ds = SentimentDataset(test_processed, y_test, deep_preprocessor.vocab, max_len)
    # 分批加载数据
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    pos_weight = compute_pos_weight(augmented_train_labels)
    vocab_size = len(deep_preprocessor.vocab)
    results = []

    print("\n" + "=" * 60)
    print("Step 3: Deep learning training (TextCNN / BiLSTM)")
    print("=" * 60)

    # 训练 TextCNN，超参：学习率 8e-4，最大训练轮次 18，分类阈值 0.5；
    textcnn = TextCNN(vocab_size, embed_dim=256, num_filters=128, filter_sizes=(2, 3, 4, 5), dropout=0.4)
    trainer_cnn = Trainer(
        textcnn,
        "TextCNN",
        lr=8e-4,
        epochs=18,
        batch_size=64,
        pos_weight=pos_weight,
        decision_threshold=0.5,
    )
    trainer_cnn.fit(train_loader, val_loader)
    # 评估
    metrics_cnn = trainer_cnn.evaluate(test_loader)
    print(
        f"\n  TextCNN test -> Acc: {metrics_cnn['acc']:.4f} | "
        f"F1: {metrics_cnn['f1']:.4f} | AUC: {metrics_cnn['auc']:.4f}"
    )

    plot_training_curve(trainer_cnn.history, "TextCNN")
    plot_confusion_matrix_simple(metrics_cnn["labels"], metrics_cnn["preds"], "TextCNN")
    plot_roc_curve_simple(metrics_cnn["labels"], metrics_cnn["probs"], "TextCNN")

    trainer_cnn.save(
        os.path.join(MODELS_DIR, "textcnn.pt"),
        metadata={"preprocessor": "deep_preprocessor.pkl", "max_len": max_len},
    )
    results.append(
        {
            "model": "TextCNN",
            "accuracy": metrics_cnn["acc"],
            "precision": precision_score(metrics_cnn["labels"], metrics_cnn["preds"], average="binary"),
            "recall": recall_score(metrics_cnn["labels"], metrics_cnn["preds"], average="binary"),
            "f1": metrics_cnn["f1"],
            "auc": metrics_cnn["auc"],
        }
    )

# 初始化双层双向带注意力 BiLSTM 网络
    bilstm = BiLSTM(
        vocab_size,
        embed_dim=256,
        hidden_dim=160,
        num_layers=2,
        dropout=0.35,
        bidirectional=True,
    )

# 实例化 Trainer，学习率 7e-4，最大 18 轮
    trainer_lstm = Trainer(
        bilstm,
        "BiLSTM",
        lr=7e-4,
        epochs=18,
        batch_size=64,
        pos_weight=pos_weight,
        decision_threshold=0.5,
    )
    trainer_lstm.fit(train_loader, val_loader)
    metrics_lstm = trainer_lstm.evaluate(test_loader)
    print(
        f"\n  BiLSTM test -> Acc: {metrics_lstm['acc']:.4f} | "
        f"F1: {metrics_lstm['f1']:.4f} | AUC: {metrics_lstm['auc']:.4f}"
    )

    plot_training_curve(trainer_lstm.history, "BiLSTM")
    plot_confusion_matrix_simple(metrics_lstm["labels"], metrics_lstm["preds"], "BiLSTM")
    plot_roc_curve_simple(metrics_lstm["labels"], metrics_lstm["probs"], "BiLSTM")

    trainer_lstm.save(
        os.path.join(MODELS_DIR, "bilstm.pt"),
        metadata={"preprocessor": "deep_preprocessor.pkl", "max_len": max_len},
    )
    results.append(
        {
            "model": "BiLSTM",
            "accuracy": metrics_lstm["acc"],
            "precision": precision_score(metrics_lstm["labels"], metrics_lstm["preds"], average="binary"),
            "recall": recall_score(metrics_lstm["labels"], metrics_lstm["preds"], average="binary"),
            "f1": metrics_lstm["f1"],
            "auc": metrics_lstm["auc"],
        }
    )

    results_df = pd.DataFrame(results)
    results_path = os.path.join(MODELS_DIR, "deep_learning_results.csv")
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 60)
    print("Deep learning training completed.")
    print("=" * 60)
    print(results_df.to_string(index=False))

    return results, trainer_cnn, trainer_lstm


def plot_training_curve(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title(f"{model_name} - Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_acc"], label="Val Acc", marker="o", color="green")
    axes[1].plot(history["val_f1"], label="Val F1", marker="s", color="orange")
    axes[1].plot(history["val_auc"], label="Val AUC", marker="^", color="steelblue")
    axes[1].set_title(f"{model_name} - Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f"{model_name.lower()}_training_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[OK] Training curve saved: {path}")
    plt.close()


def plot_confusion_matrix_simple(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
    plt.title(f"{model_name} - Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f"{model_name.lower()}_cm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[OK] Confusion matrix saved: {path}")
    plt.close()


def plot_roc_curve_simple(y_true, y_prob, model_name):
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(MODELS_DIR, f"{model_name.lower()}_roc.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[OK] ROC curve saved: {path}")
    plt.close()


if __name__ == "__main__":
    print("Use: python main.py --step 3")

