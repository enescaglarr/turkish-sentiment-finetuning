"""Veri yükleme, temizleme ve train/dev/test bölme (notebook'un 1-2. bölümleri)."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).parent / "data"
RANDOM_STATE = 42
_WORD_RE = re.compile(r"[^a-zçğıöşü\s]")


def tokenize(text: str) -> list[str]:
    """Küçük harfe çevir, sadece harfleri (Türkçe dahil) tut, kelimelere böl."""
    return _WORD_RE.sub("", text.lower()).split()


def load_raw() -> pd.DataFrame:
    """tr_polarity.pos / .neg dosyalarını okur (ISO-8859-9). label: positive/negative."""
    def read(name: str) -> list[str]:
        with open(DATA_DIR / name, encoding="iso-8859-9") as f:
            return [line.strip() for line in f]

    pos, neg = read("tr_polarity.pos"), read("tr_polarity.neg")
    return pd.DataFrame({
        "text": pos + neg,
        "label": ["positive"] * len(pos) + ["negative"] * len(neg),
    })


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Boş / sadece noktalama içeren satırları at, label'ı 1/0'a çevir, uzunluk sütunları ekle."""
    df = df.copy()
    df["char_length"] = df["text"].str.len()
    df["word_length"] = df["text"].map(lambda t: len(tokenize(t)))
    df = df[df["word_length"] > 0].reset_index(drop=True)
    df["label"] = (df["label"].str.strip().str.lower() == "positive").astype(int)
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def split(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Stratified 70/15/15 train/dev/test."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=random_state, stratify=df["label"]
    )
    dev_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=random_state, stratify=temp_df["label"]
    )
    return (
        train_df.reset_index(drop=True),
        dev_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def top_words(texts, n: int = 20) -> list[tuple[str, int]]:
    counter: Counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    return counter.most_common(n)


if __name__ == "__main__":
    raw = load_raw()
    print("Ham veri:", raw.shape, raw["label"].value_counts().to_dict())
    df = load_clean()
    print("Temiz veri:", df.shape, df["label"].value_counts().to_dict())
    tr, dv, te = split(df)
    print("Split:", len(tr), len(dv), len(te))
