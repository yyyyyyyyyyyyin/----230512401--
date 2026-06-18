"""
数据预处理模块，负责真实数据加载、清洗、分词和数据集划分。
"""
import os
import re
import pickle
import urllib.request

import jieba
import pandas as pd
from sklearn.model_selection import train_test_split

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
STOPWORDS_DIR = os.path.join(DATA_DIR, 'stopwords')

REAL_DATA_CANDIDATES = [
    os.path.join(DATA_DIR, 'real_reviews.csv'),
    os.path.join(DATA_DIR, 'chnsenticorp.csv'),
    os.path.join(DATA_DIR, 'ChnSentiCorp.csv'),
    os.path.join(DATA_DIR, 'ChnSentiCorp_htl_all.csv'),
]


# ==================== 停用词加载 ====================
def load_stopwords(stopwords_path=None):
    """加载停用词表。"""
    if stopwords_path is None:
        stopwords_path = os.path.join(STOPWORDS_DIR, 'stopwords.txt')

    default_stopwords = {
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
        '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
        '自己', '这', '那', '们', '它', '他', '这个', '那个', '什么', '怎么',
        '为什么', '如何', '哪', '哪些', '多少', '几', '吗', '呢', '啊', '呀', '吧',
        '哦', '嗯', '被', '把', '对', '与', '及', '而', '但', '并', '或', '因', '于',
        '如果', '因为', '所以', '虽然', '然后', '不过', '只是', '已经', '正在', '可以',
        '应该', '必须', '需要', '想', '还是', '非常', '最', '更', '太', '再', '又',
    }

    if os.path.exists(stopwords_path):
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            custom_stopwords = {line.strip() for line in f if line.strip()}
        return default_stopwords | custom_stopwords
    return default_stopwords


# ==================== 文本清洗 ====================
def clean_text(text):
    """清洗文本中的噪声。"""
    if not isinstance(text, str):
        return ""

    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+#?', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    emoji_pattern = re.compile(
        "["
        "\U0001F300-\U0001F5FF"
        "\U0001F600-\U0001F64F"
        "\U0001F680-\U0001F6FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA70-\U0001FAFF"
        "\U0001F1E0-\U0001F1FF"
        "]+",
        flags=re.UNICODE
    )
    text = emoji_pattern.sub('', text)
    text = re.sub(r'[^\u4e00-\u9fff\w\s]', ' ', text)
    return text.strip()


# ==================== 分词与停用词过滤 ====================
def tokenize_and_filter(text, stopwords, use_stopwords=True):
    """分词并过滤停用词。"""
    text = clean_text(text)
    words = jieba.cut(text)
    if use_stopwords:
        return [
            w.strip() for w in words
            if w.strip() and len(w.strip()) > 1 and w.strip() not in stopwords
        ]
    return [w.strip() for w in words if w.strip() and len(w.strip()) > 1]


def normalize_sentiment_dataframe(df):
    """将不同来源的数据统一为 text / label 两列。"""
    if df is None or df.empty:
        raise ValueError("输入数据为空")

    rename_map = {}
    for col in df.columns:
        lower = str(col).strip().lower()
        if lower in {'text', 'sentence', 'review', 'reviews', 'content', 'comment'}:
            rename_map[col] = 'text'
        elif lower in {'label', 'labels', 'sentiment', 'polarity'}:
            rename_map[col] = 'label'

    df = df.rename(columns=rename_map)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError(f"无法识别文本/标签列，当前列为: {list(df.columns)}")

    df = df[['text', 'label']].copy()
    df['text'] = df['text'].astype(str).str.strip()
    df = df[df['text'] != ''].copy()
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label']).copy()
    df['label'] = df['label'].astype(int)
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)

    if df.empty:
        raise ValueError("清洗后没有可用样本")
    return df


def load_local_real_dataset():
    """优先加载本地真实数据集。"""
    for path in REAL_DATA_CANDIDATES:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = normalize_sentiment_dataframe(df)
            return df, path
    raise FileNotFoundError("未找到本地真实数据集文件")


def try_load_hf_chnsenticorp(cache_dir=None):
    """尝试从 Hugging Face 加载 ChnSentiCorp。"""
    from datasets import load_dataset

    candidates = [
        'shibing624/ChnSentiCorp',
        'lansinuote/ChnSentiCorp',
        'Tanwei/ChnSentiCorp',
    ]

    last_error = None
    for name in candidates:
        try:
            ds = load_dataset(name, cache_dir=cache_dir)
            parts = []
            for split_name in ds.keys():
                part = ds[split_name].to_pandas()
                part = normalize_sentiment_dataframe(part)
                parts.append(part)
            df = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
            return df, name
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Hugging Face 数据集加载失败: {last_error}")


def can_reach_huggingface(timeout=3):
    """快速检查当前环境是否能连通 Hugging Face。"""
    test_urls = [
        'https://huggingface.co',
        'https://datasets-server.huggingface.co',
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
    """
    统一数据加载入口。
    优先级: 本地真实数据 > Hugging Face ChnSentiCorp
    """
    try:
        df, source = load_local_real_dataset()
        return df, {'type': 'local_real', 'source': source}
    except Exception as local_error:
        if can_reach_huggingface():
            try:
                df, source = try_load_hf_chnsenticorp(cache_dir=cache_dir)
                return df, {'type': 'huggingface_real', 'source': source}
            except Exception as hf_error:
                raise RuntimeError(
                    f"本地真实数据加载失败: {local_error}; "
                    f"Hugging Face 数据集加载失败: {hf_error}"
                ) from hf_error
        raise RuntimeError(
            f"本地真实数据加载失败: {local_error}; 当前环境无法连接 Hugging Face"
        ) from local_error


# ==================== 停用词文件生成 ====================
def generate_stopwords_file(save_path=None):
    """生成停用词文件。"""
    stopwords = load_stopwords()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for word in sorted(stopwords):
                f.write(word + '\n')
    return stopwords


# ==================== 文本预处理器 ====================
class TextPreprocessor:
    """文本预处理器。"""

    def __init__(self, stopwords_path=None, max_features=5000, use_stopwords=True):
        self.stopwords = load_stopwords(stopwords_path)  # 加载停用词表
        self.max_features = max_features # 词表最大容量
        self.use_stopwords = use_stopwords # 启用停用词过滤
        self.vocab = {} # 词→索引映射字典
        self.vocab_size = 0

    def preprocess(self, texts):
        """批量预处理文本。""" # 对每条文本：分词 → 过滤停用词/特殊字符 → 空格拼接
        results = []
        for text in texts:
            words = tokenize_and_filter(text, self.stopwords, self.use_stopwords)
            results.append(' '.join(words))
        return results

    def build_vocab(self, texts, min_freq=2):
        """构建词表。"""
        from collections import Counter

        word_counter = Counter()
        for text in texts:
            words = text.split() if isinstance(text, str) else text
            word_counter.update(words) # 统计每个单词的出现次数

        # <PAD>：填充符，索引 0；文本长度不一致时补短句子用
        # <UNK>：未知词，索引 1；测试 / 预测时遇到词表不存在的生词统一映射为该索引
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2 # 普通单词起始索引
        for word, freq in word_counter.items():
            if freq >= min_freq:
                self.vocab[word] = idx
                idx += 1 # 索引自增，下一个单词使用更大的数字
                if idx >= self.max_features:
                    break
        self.vocab_size = len(self.vocab)
        return self.vocab

    def text_to_sequence(self, text):
        """将文本转换为索引序列。"""
        words = text.split() if isinstance(text, str) else text
        return [self.vocab.get(word, self.vocab['<UNK>']) for word in words]

    def pad_sequence(self, seq, max_len=100):
        """对序列做 padding。"""
        if len(seq) >= max_len:
            return seq[:max_len] 
        # 如果当前序列长度 ≥ 设定最大长度，截断，只保留前max_len个数字，多余部分丢弃。
        # 序列长度不足 max_len 时，在末尾填充 PAD 索引补齐长度：
        return seq + [self.vocab['<PAD>']] * (max_len - len(seq))

    def save(self, path):
        """保存预处理器。"""
        with open(path, 'wb') as f:
            pickle.dump({
                'stopwords': self.stopwords,
                'max_features': self.max_features,
                'vocab': self.vocab,
                'vocab_size': self.vocab_size,
            }, f)

    def load(self, path):
        """加载预处理器。"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.stopwords = data['stopwords']
        self.max_features = data['max_features']
        self.vocab = data['vocab']
        self.vocab_size = data['vocab_size']


# ==================== 数据集划分 ====================
def split_data(df, test_size=0.2, val_size=0.1):
    """划分训练/验证/测试集。"""
    min_class_count = df['label'].value_counts().min()

    if len(df) < 10 or min_class_count < 2:
        raise ValueError("数据量过小，无法进行训练/验证/测试划分。请至少为每个类别准备 2 条以上样本。")

    try:
        train_val, test = train_test_split(
            df,
            test_size=test_size,
            random_state=42,
            # 分层抽样，保证训练、测试集中各类别占比和原始数据一致
            stratify=df['label'] 
        )
        # 对训练验证合集二次分层划分，分出训练集、验证集
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            random_state=42,
            stratify=train_val['label']
        )
    except ValueError:
        train_val, test = train_test_split(df, test_size=test_size, random_state=42, shuffle=True)
        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(train_val, test_size=val_size_adjusted, random_state=42, shuffle=True)
    return train, val, test


if __name__ == '__main__':
    print("=" * 60)
    print("Step 1: 数据预处理")
    print("=" * 60)

    stopwords_path = os.path.join(DATA_DIR, 'stopwords', 'stopwords.txt')
    generate_stopwords_file(stopwords_path)
    print(f"[OK] 停用词文件已生成: {stopwords_path}")

    df, data_meta = load_sentiment_dataset(cache_dir=os.path.join(DATA_DIR, 'hf_cache'))
    print(f"[OK] 数据集已加载: {data_meta['source']}")
    print(f"     数据源类型: {data_meta['type']}")
    print(f"     数据量: {len(df)} 条")
    print(f"     积极评论: {(df['label'] == 1).sum()} 条")
    print(f"     消极评论: {(df['label'] == 0).sum()} 条")

    train, val, test = split_data(df)
    print("[OK] 数据集划分完成")
    print(f"     训练集: {len(train)} 条")
    print(f"     验证集: {len(val)} 条")
    print(f"     测试集: {len(test)} 条")

    preprocessor = TextPreprocessor()
    sample_text = "这家酒店服务很好，房间干净整洁，下次还会再来。"
    tokens = preprocessor.preprocess([sample_text])[0]
    print(f"\n[OK] 分词测试: '{sample_text}'")
    print(f"     分词结果: {tokens}")

    print("\n" + "=" * 60)
    print("数据预处理模块测试完成")
    print("=" * 60)
