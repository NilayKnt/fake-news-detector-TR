"""Veriyi okuma ve temizleme."""
import re
from pathlib import Path

import pandas as pd

PATH = Path(__file__).parent / "fctr.csv"


def clean(text):
    """Türkçe İ/I'ya dikkat ederek küçük harfe çevir, noktalamayı sil."""
    text = str(text).replace("İ", "i").replace("I", "ı").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def load_all():
    """Tüm kayıtlar (benzer doğrulama araması için)."""
    df = pd.read_csv(PATH, sep="\t")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["claim", "label", "date"])
    df["text"] = df["claim"].apply(clean)
    df = df[df["text"] != ""]
    return df.sort_values("date").reset_index(drop=True)


def load_binary(df):
    """Yalnızca doğru (0) ve yanlış (1)."""
    data = df[df["label"].isin(["doğru", "yanlış"])].drop_duplicates(subset=["text"]).copy()
    data["target"] = data["label"].map({"doğru": 0, "yanlış": 1})
    return data.reset_index(drop=True)