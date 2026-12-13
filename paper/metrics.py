"""Bir test katı için klasik ve çabaya duyarlı (effort-aware) değerlendirme ölçütleri.

Çabaya duyarlı değerlendirme, sınıfları bir sıralamaya göre baştan sona inceleyen bir test ekibini canlandırır:
ekip, toplam çabanın %20'si dolana kadar sınıfları açar ve bu sırada kaç hatalı sınıf bulduğuna bakılır.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

BUDGET = 0.2  # inceleme bütçesi: toplam çabanın %20'si
REFERENCES = ["ManualUp", "ManualDown", "Random"]  # eğitim gerektirmeyen sıralamalar


def classical_metrics(target, proba):
    """Eşikten bağımsız iki ölçüt (AUC, PR-AUC) ve 0,5 eşiğine bağlı ölçütler."""
    pred = (proba >= 0.5).astype(int)
    return {"AUC": roc_auc_score(target, proba), "PR-AUC": average_precision_score(target, proba),
            "MCC": matthews_corrcoef(target, pred), "F1": f1_score(target, pred),
            "Precision": precision_score(target, pred, zero_division=0), "Recall": recall_score(target, pred),
            "Accuracy": accuracy_score(target, pred)}


def order_by(*keys, tie):
    """Sınıfları anahtarlara göre (öncelik sırasıyla) büyükten küçüğe sıralar; eşitlikleri tie ile bozar."""
    return np.lexsort((tie, *[-np.asarray(key, dtype=float) for key in reversed(keys)]))


def lift_curve(order, target, effort):
    """Birikimli çaba payı (x) ve bulunan hatalı sınıf payı (y); başlangıç noktası (0, 0)."""
    x = np.r_[0, np.cumsum(effort[order])] / effort.sum()
    y = np.r_[0, np.cumsum(target[order])] / target.sum()
    return x, y


def area(order, target, effort):
    x, y = lift_curve(order, target, effort)
    return np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)


def effort_metrics(order, target, effort):
    """Popt, Recall@20%, PII@20% ve IFA.

    Bütçe kuralı: sınıflar sırayla incelenir; birikimli çaba bütçeyi aşacaksa durulur (sınıfın bir kısmı
    incelenmez). Popt, sıralamanın eğri altındaki alanını en iyi (hata yoğunluğuna göre) ve en kötü
    sıralamanınkiyle karşılaştırır: 1 en iyi, 0 en kötü sıralamadır.
    """
    density = target / effort
    best = area(np.argsort(-density, kind="stable"), target, effort)
    worst = area(np.argsort(density, kind="stable"), target, effort)
    inspected = np.cumsum(effort[order]) <= BUDGET * effort.sum()
    return {"Popt": 1 - (best - area(order, target, effort)) / (best - worst),
            "Recall@20%": target[order][inspected].sum() / target.sum(),
            "PII@20%": inspected.mean(),
            "IFA": int(np.argmax(target[order] > 0))}


def rankings(proba, loc, tie):
    """Çaba ayarına göre sıralamalar.

    LOC       : çaba satır sayısıdır; model sıralaması CBS+ (önce p >= 0,5 olanlar, her grupta p/LOC büyükten küçüğe)
    LOC-prob  : çaba satır sayısıdır; model yalnızca olasılığa göre sıralar
    class     : her sınıfın çabası aynıdır; model olasılığa göre sıralar
    """
    return {"LOC": order_by(proba >= 0.5, proba / loc, tie=tie), "LOC-prob": order_by(proba, tie=tie),
            "class": order_by(proba, tie=tie)}


def reference_scores(loc, tie):
    """Eğitim gerektirmeyen sıralamaların puanları: küçükten büyüğe, büyükten küçüğe ve rastgele."""
    return {"ManualUp": -loc, "ManualDown": loc, "Random": tie}


def fold_rows(test_loc, target, proba, seed, with_references):
    """Bir test katının bütün ölçütlerini model (TabPFN) ve istenirse basit sıralamalar için döndürür."""
    loc = np.maximum(np.asarray(test_loc, dtype=float), 1)  # 0 satırlı sınıf da incelenir: en az 1 satır
    target = np.asarray(target, dtype=float)
    effort = {"LOC": loc, "LOC-prob": loc, "class": np.ones(len(loc))}
    tie = np.random.default_rng(seed).random(len(loc))  # her katta bütün sıralamalar için aynı

    rows = [{"model": "TabPFN", **classical_metrics(target, proba),
             **effort_columns(rankings(proba, loc, tie), target, effort)}]
    if with_references:
        for name, score in reference_scores(loc, tie).items():
            order = order_by(score, tie=tie)
            rows.append({"model": name, "AUC": roc_auc_score(target, score),
                         "PR-AUC": average_precision_score(target, score),
                         **effort_columns(dict.fromkeys(effort, order), target, effort)})
    return rows


def effort_columns(orders, target, effort):
    """Her çaba ayarının ölçütlerini 'ölçüt (ayar)' adlı sütunlara yazar."""
    columns = {}
    for variant, order in orders.items():
        for metric, value in effort_metrics(order, target, effort[variant]).items():
            if not (metric == "PII@20%" and variant == "class"):  # sabit çabada her zaman yaklaşık %20
                columns[f"{metric} ({variant})"] = value
    return columns
