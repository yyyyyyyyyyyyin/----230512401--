"""
Data preprocessing utilities for Chinese sentiment analysis.
"""

import os
import pickle
import re
import urllib.request

import jieba
import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
STOPWORDS_DIR = os.path.join(DATA_DIR, "stopwords")

REAL_DATA_CANDIDATES = [
    os.path.join(DATA_DIR, "real_reviews.csv"),
    os.path.join(DATA_DIR, "chnsenticorp.csv"),
    os.path.join(DATA_DIR, "ChnSentiCorp.csv"),
    os.path.join(DATA_DIR, "ChnSentiCorp_htl_all.csv"),
]

DEFAULT_STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "们", "它", "这个", "那个", "什么", "怎么", "为什么", "如何",
    "哪", "哪些", "多少", "几", "吗", "呢", "啊", "呀", "哦", "吧", "被", "把", "对",
    "而", "并", "及", "与", "或", "如果", "因为", "所以", "然后", "只是", "已经", "正在",
    "可以", "应该", "必须", "需要", "还是", "非常", "最", "更", "太", "又",
}

DEEP_KEEP_TOKENS = {
    "虽然", "但是", "不过", "然而", "可是", "却", "而且", "并且",
    "满意", "失望", "喜欢", "推荐", "值得", "后悔", "一般", "糟糕",
    "干净", "脏", "贵", "便宜", "慢", "差", "好", "棒", "赞",
}

DEEP_ALLOW_SINGLE_CHARS = {"贵", "差", "好", "慢", "脏", "棒", "赞", "值", "吵"}


def load_stopwords(stopwords_path=None):
    """Load stopwords from the built-in list plus optional custom file."""
    if stopwords_path is None:
        stopwords_path = os.path.join(STOPWORDS_DIR, "stopwords.txt")

    stopwords = set(DEFAULT_STOPWORDS)
    if os.path.exists(stopwords_path):
        with open(stopwords_path, "r", encoding="utf-8") as f:
            stopwords |= {line.strip() for line in f if line.strip()}
    return stopwords


def clean_text(text):
    """Clean noisy text while preserving Chinese content."""
    if not isinstance(text, str):
        return ""

    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"http[s]?://\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+#?", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    emoji_pattern = re.compile(
        "["
        "\U0001F300-\U0001F5FF"
        "\U0001F600-\U0001F64F"
        "\U0001F680-\U0001F6FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA70-\U0001FAFF"
        "\U0001F1E0-\U0001F1FF"
        "]+",
        flags=re.UNICODE,
    )
    text = emoji_pattern.sub("", text)
    text = re.sub(r"[^\u4e00-\u9fff\w\s]", " ", text)
    return text.strip()


def tokenize_and_filter(
    text,
    stopwords,
    use_stopwords=True,
    keep_tokens=None,
    min_token_len=2,
    allow_single_chars=None,
):
    """Tokenize text and optionally filter stopwords."""
    keep_tokens = keep_tokens or set()
    allow_single_chars = allow_single_chars or set()

    text = clean_text(text)
    words = jieba.lcut(text)
    results = []
    for raw_word in words:
        word = raw_word.strip()
        if not word:
            continue
        if len(word) < min_token_len and word not in allow_single_chars:
            continue
        if use_stopwords and word in stopwords and word not in keep_tokens:
            continue
        results.append(word)
    return results


def normalize_sentiment_dataframe(df):
    """Normalize dataset columns to text/label."""
    if df is None or df.empty:
        raise ValueError("输入数据为空")

    rename_map = {}
    for col in df.columns:
        lower = str(col).strip().lower()
        if lower in {"text", "sentence", "review", "reviews", "content", "comment"}:
            rename_map[col] = "text"
        elif lower in {"label", "labels", "sentiment", "polarity"}:
            rename_map[col] = "label"

    df = df.rename(columns=rename_map)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"无法识别文本/标签列，当前列为: {list(df.columns)}")

    df = df[["text", "label"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    if df.empty:
        raise ValueError("清洗后没有可用样本")
    return df


def load_local_real_dataset():
    """Load a local real dataset first if available."""
    for path in REAL_DATA_CANDIDATES:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return normalize_sentiment_dataframe(df), path
    raise FileNotFoundError("未找到本地真实数据集文件")


def try_load_hf_chnsenticorp(cache_dir=None):
    """Try loading ChnSentiCorp from Hugging Face."""
    from datasets import load_dataset

    candidates = [
        "shibing624/ChnSentiCorp",
        "lansinuote/ChnSentiCorp",
        "Tanwei/ChnSentiCorp",
    ]

    last_error = None
    for name in candidates:
        try:
            ds = load_dataset(name, cache_dir=cache_dir)
            parts = []
            for split_name in ds.keys():
                part = normalize_sentiment_dataframe(ds[split_name].to_pandas())
                parts.append(part)
            df = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
            return df, name
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Hugging Face 数据集加载失败: {last_error}")


def can_reach_huggingface(timeout=3):
    """Quick network probe before trying HF dataset loading."""
    test_urls = [
        "https://huggingface.co",
        "https://datasets-server.huggingface.co",
    ]
    for url in test_urls:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def load_sentiment_dataset(cache_dir=None):
    """Unified dataset loading entry."""
    try:
        df, source = load_local_real_dataset()
        return df, {"type": "local_real", "source": source}
    except Exception as local_error:
        if can_reach_huggingface():
            try:
                df, source = try_load_hf_chnsenticorp(cache_dir=cache_dir)
                return df, {"type": "huggingface_real", "source": source}
            except Exception as hf_error:
                raise RuntimeError(
                    f"本地真实数据加载失败: {local_error}; Hugging Face 数据集加载失败: {hf_error}"
                ) from hf_error
        raise RuntimeError(
            f"本地真实数据加载失败: {local_error}; 当前环境无法连接 Hugging Face"
        ) from local_error


def generate_stopwords_file(save_path=None):
    """Write the stopwords file used by the project."""
    stopwords = load_stopwords()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            for word in sorted(stopwords):
                f.write(word + "\n")
    return stopwords


class TextPreprocessor:
    """Generic text preprocessor for traditional ML or deep learning."""

    def __init__(
        self,
        stopwords_path=None,
        max_features=5000,
        use_stopwords=True,
        keep_tokens=None,
        min_token_len=2,
        allow_single_chars=None,
        mode="traditional",
    ):
        self.stopwords = load_stopwords(stopwords_path)
        self.max_features = max_features
        self.use_stopwords = use_stopwords
        self.keep_tokens = set(keep_tokens or set())
        self.min_token_len = min_token_len
        self.allow_single_chars = set(allow_single_chars or set())
        self.mode = mode
        self.vocab = {}
        self.vocab_size = 0

    def preprocess(self, texts):
        results = []
        for text in texts:
            words = tokenize_and_filter(
                text,
                self.stopwords,
                use_stopwords=self.use_stopwords,
                keep_tokens=self.keep_tokens,
                min_token_len=self.min_token_len,
                allow_single_chars=self.allow_single_chars,
            )
            results.append(" ".join(words))
        return results

    def build_vocab(self, texts, min_freq=2):
        from collections import Counter

        word_counter = Counter()
        for text in texts:
            words = text.split() if isinstance(text, str) else text
            word_counter.update(words)

        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        idx = 2
        for word, freq in word_counter.most_common():
            if freq < min_freq:
                continue
            self.vocab[word] = idx
            idx += 1
            if idx >= self.max_features:
                break

        self.vocab_size = len(self.vocab)
        return self.vocab

    def text_to_sequence(self, text):
        words = text.split() if isinstance(text, str) else text
        return [self.vocab.get(word, self.vocab["<UNK>"]) for word in words]

    def pad_sequence(self, seq, max_len=100):
        if len(seq) >= max_len:
            return seq[:max_len]
        return seq + [self.vocab["<PAD>"]] * (max_len - len(seq))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "stopwords": self.stopwords,
                    "max_features": self.max_features,
                    "use_stopwords": self.use_stopwords,
                    "keep_tokens": sorted(self.keep_tokens),
                    "min_token_len": self.min_token_len,
                    "allow_single_chars": sorted(self.allow_single_chars),
                    "mode": self.mode,
                    "vocab": self.vocab,
                    "vocab_size": self.vocab_size,
                },
                f,
            )

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.stopwords = data["stopwords"]
        self.max_features = data["max_features"]
        self.use_stopwords = data.get("use_stopwords", True)
        self.keep_tokens = set(data.get("keep_tokens", []))
        self.min_token_len = data.get("min_token_len", 2)
        self.allow_single_chars = set(data.get("allow_single_chars", []))
        self.mode = data.get("mode", "traditional")
        self.vocab = data["vocab"]
        self.vocab_size = data["vocab_size"]


def build_deep_learning_preprocessor(stopwords_path=None, max_features=12000):
    """Factory for a deep-model-friendly preprocessor."""
    return TextPreprocessor(
        stopwords_path=stopwords_path,
        max_features=max_features,
        use_stopwords=False,
        keep_tokens=DEEP_KEEP_TOKENS,
        min_token_len=1,
        allow_single_chars=DEEP_ALLOW_SINGLE_CHARS,
        mode="deep_learning",
    )


def split_data(df, test_size=0.2, val_size=0.1):
    """Split into train/val/test with stratification when possible."""
    min_class_count = df["label"].value_counts().min()
    if len(df) < 10 or min_class_count < 2:
        raise ValueError("数据量过小，无法进行训练/验证/测试划分。")

    try:
        train_val, test = train_test_split(
            df,
            test_size=test_size,
            random_state=42,
            stratify=df["label"],
        )
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            random_state=42,
            stratify=train_val["label"],
        )
    except ValueError:
        train_val, test = train_test_split(df, test_size=test_size, random_state=42, shuffle=True)
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            random_state=42,
            shuffle=True,
        )
    return train, val, test

