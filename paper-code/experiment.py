"""TabPFN v2 deneyleri: her sistemde 10 kez tekrarlanan tabakalı 5 katlı çapraz doğrulama (250 dış kat).

Her dış katta aynı test sınıfları için üç grup ayar çalışır:
  full                  bütün eğitim verisi ve 39 özellik (ana deney)
  train-10/-25/-50      eğitim verisinin %10, %25 ve %50'si (veri verimliliği)
  only-X / without-X    yalnızca X özellik ailesi ya da X dışındaki aileler (özellik aileleri)

Test sınıflarının olasılıkları results/predictions.csv.gz dosyasına, eğitim süreleri results/fit_times.csv
dosyasına eklenir. Ölçütler bu olasılıklardan analysis.py ile hesaplanır. Yarıda kalan bir çalıştırma aynı
komutla kaldığı yerden sürer.

Usage:  python paper-code/experiment.py                         (bütün ayarlar; GPU varsa onu kullanır)
        python paper-code/experiment.py --settings full --systems lucene
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedStratifiedKFold
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from data import FAMILIES, SYSTEMS, all_features, load_dataset

RESULTS = Path(__file__).resolve().parent / "results"
PREDICTIONS = RESULTS / "predictions.csv.gz"
FIT_TIMES = RESULTS / "fit_times.csv"
SEED = 2026
N_SPLITS, N_REPEATS = 5, 10
FRACTIONS = [0.10, 0.25, 0.50]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["setting", "system", "repeat", "fold"]


def setting_names():
    return ["full", *[f"train-{round(100 * f)}" for f in FRACTIONS],
            *[f"{kind}-{family}" for family in FAMILIES for kind in ("only", "without")]]


def experiment_settings(families):
    """Ayar adı -> (eğitim verisinin kullanılan payı, özellik listesi)."""
    features = all_features(families)
    settings = {"full": (1.0, features)}
    settings |= {f"train-{round(100 * f)}": (f, features) for f in FRACTIONS}
    for family, columns in families.items():
        settings[f"only-{family}"] = (1.0, columns)
        settings[f"without-{family}"] = (1.0, [c for c in features if c not in columns])
    assert list(settings) == setting_names()
    return settings


def subsample(train_idx, y, fraction, seed):
    """Eğitim katından, hatalı/temiz oranını koruyarak bir alt küme seçer.

    Aynı tohumla her sınıf etiketinin karıştırılmış sırasının başı alındığı için küçük alt kümeler büyüklerin
    içindedir (%10 ⊂ %25 ⊂ %50); öğrenme eğrisi bu sayede daha az gürültülüdür.
    """
    
    if fraction == 1.0:
        return train_idx
    rng = np.random.default_rng(seed)
    keep = [rng.permutation(train_idx[y[train_idx] == label]) for label in (0, 1)]
    keep = [idx[: max(1, round(fraction * len(idx)))] for idx in keep]
    return np.sort(np.concatenate(keep))


def tabpfn_proba(X_train, y_train, X_test, seed):
    """TabPFN v2 (Hollmann vd., 2025): paketin v2 varsayılanları (8 üyeli topluluk), sabit tohum.

    balance_probabilities, olasılıkları eğitimdeki sınıf oranlarına göre dengeler (sınıf ağırlıklandırmasının
    karşılığı). Olasılıkların sırasını değiştirmez; 0,5 eşiğine bağlı ölçütleri ve CBS+ sıralamasını etkiler.
    Veri, modelin sınırlarının (10.000 örnek, 500 özellik) içindedir; ignore_pretraining_limits yalnızca GPU
    olmayan bilgisayarlarda da çalışmaya izin verir.
    """
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=8, balance_probabilities=True, random_state=seed, device=DEVICE,
        ignore_pretraining_limits=True)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def append(frame, path, **csv_options):
    frame.to_csv(path, mode="a", header=not path.exists(), index=False, **csv_options)


def main(setting_names, systems, n_repeats):
    df, families = load_dataset()
    settings = experiment_settings(families)
    RESULTS.mkdir(exist_ok=True)
    done = set(pd.read_csv(FIT_TIMES)[KEYS].itertuples(index=False, name=None)) if FIT_TIMES.exists() else set()
    print(f"Cihaz: {DEVICE}")

    for name in setting_names:
        fraction, features = settings[name]
        for system in systems:
            data = df[df["system"] == system].reset_index(drop=True)
            X, y = data[features], data["defective"].to_numpy()
            splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=SEED)
            seconds = []
            for k, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
                repeat, fold = divmod(k, N_SPLITS)
                if (name, system, repeat, fold) in done:
                    continue
                seed = SEED + k
                train_idx = subsample(train_idx, y, fraction, seed)
                start = time.perf_counter()
                proba = tabpfn_proba(X.iloc[train_idx], y[train_idx], X.iloc[test_idx], seed)
                seconds.append(time.perf_counter() - start)
                key = {"setting": name, "system": system, "repeat": repeat, "fold": fold}
                append(pd.DataFrame({**key, "row": test_idx, "proba": proba}), PREDICTIONS,
                       compression="gzip", float_format="%.8g")
                append(pd.DataFrame([{**key, "n_train": len(train_idx), "seconds": seconds[-1]}]), FIT_TIMES)
            if seconds:
                print(f"{name:16s} {system:8s} {len(seconds):3d} kat, ortanca {np.median(seconds):.2f} sn", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", choices=setting_names(), default=setting_names())
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    args = parser.parse_args()
    main(args.settings, args.systems, args.repeats)
