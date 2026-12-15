"""
Bug Prediction Dataset'in sınıf düzeyindeki dört tablosunu tek bir analiz tablosunda birleştirir.

Her tablo bir özellik ailesidir: kaynak kod metrikleri, değişim geçmişi, geçmiş hatalar ve değişim entropisi.
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SYSTEMS = ["eclipse", "equinox", "lucene", "mylyn", "pde"]
TARGETS = ["bugs", "nonTrivialBugs", "majorBugs", "criticalBugs", "highPriorityBugs"]
FAMILIES = {"code": "single-version-ck-oo.csv", "change": "change-metrics.csv",
            "defects": "bug-metrics.csv", "entropy": "complexity-code-change.csv"}
DERIVED = ["codeChurnUntil", "avgCodeChurnUntil", "lcom"]  # başka sütunların tam fonksiyonu olan sütunlar


def read_metrics(path):
    """';' ile ayrılmış sınıf düzeyindeki bir tabloyu okur ve sütun adlarını temizler."""
    df = pd.read_csv(path, sep=";", skipinitialspace=True).dropna(axis=1, how="all")
    df.columns = df.columns.str.strip().str.rstrip(":")
    df["classname"] = df["classname"].str.strip()
    return df


def load_dataset(raw_dir=RAW_DIR):
    """Beş sistemin tablolarını birleştirir.

    Analiz tablosunu ve özellik ailelerini ({aile: sütun listesi}) döndürür. Hedef, sürümden sonraki altı ayda
    en az bir hata bildirilmiş olmasıdır (defective = bugs > 0). Modelin kullandığı özellikler, ailelerin
    birleşimidir (39 sütun).
    """
    frames, families = [], {}
    for system in SYSTEMS:
        merged = None
        for family, name in FAMILIES.items():
            table = read_metrics(next((raw_dir / system).rglob(name)))
            families[family] = [c for c in table.columns if c not in ["classname", *TARGETS, *DERIVED]]
            if merged is None:
                merged = table
            else:
                assert table["classname"].equals(merged["classname"]), f"{system}: sınıf listeleri farklı"
                merged = merged.merge(table.drop(columns=TARGETS, errors="ignore"), on="classname",
                                      validate="one_to_one")
        frames.append(merged.assign(system=system))
    df = pd.concat(frames, ignore_index=True)
    df["defective"] = (df["bugs"] > 0).astype(int)
    return df, families


def all_features(families):
    """Bütün ailelerin sütunları, tablodaki sırayla."""
    return [column for columns in families.values() for column in columns]
