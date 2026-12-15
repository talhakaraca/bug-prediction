"""TabPFN deneylerinin analizi: kat düzeyi ölçütler, özetler, istatistiksel testler ve şekiller.

Input:   results/predictions.csv.gz ve results/fit_times.csv (experiment.py çıktıları)
Output:  results/ klasöründe ölçüt ve test tabloları, figures/ klasöründe şekiller (PDF ve PNG)

Usage:   python paper-code/analysis.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import SYSTEMS, load_dataset  # noqa: E402
from experiment import FIT_TIMES, FRACTIONS, N_SPLITS, PREDICTIONS, RESULTS, SEED, setting_names  # noqa: E402
from metrics import BUDGET, REFERENCES, fold_rows, lift_curve, order_by, rankings, reference_scores  # noqa: E402

FIGURES = Path(__file__).resolve().parent / "figures"
FOLD_KEYS = ["system", "repeat", "fold"]
SYSTEM_NAMES = {"eclipse": "Eclipse", "equinox": "Equinox", "lucene": "Lucene", "mylyn": "Mylyn", "pde": "PDE"}
CLASSICAL = ["AUC", "PR-AUC", "MCC", "F1"]
EFFORT = [f"{m} ({v})" for v in ["LOC", "LOC-prob", "class"] for m in ["Popt", "Recall@20%", "PII@20%", "IFA"]
          if not (m == "PII@20%" and v == "class")]
LOWER_IS_BETTER = {m for m in EFFORT if m.startswith("IFA")}
NO_DIRECTION = {m for m in EFFORT if m.startswith("PII")}
STYLE = {"TabPFN": ("#1f5fae", "o", "-"), "TabPFN (p only)": ("#7fb2e5", "o", "--"),
         "ManualUp": ("#d95f02", "^", "-"), "ManualDown": ("#7570b3", "v", "-"),
         "Random": ("#8c8c8c", "x", ":"), "Optimal": ("#000000", None, ":")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})


# -------------------------------- kat düzeyi ölçütler --------------------------------

def load_predictions():
    """Olasılıkları sınıfların satır sayısı ve etiketiyle birleştirir; yarıda kalmış yazımlardan gelen tekrarları atar."""
    df, _ = load_dataset()
    pred = pd.read_csv(PREDICTIONS).drop_duplicates(["setting", *FOLD_KEYS, "row"], keep="last")
    info = pd.concat([df[df["system"] == s].reset_index(drop=True)[["numberOfLinesOfCode", "defective"]]
                      .rename_axis("row").reset_index().assign(system=s) for s in SYSTEMS])
    return pred.merge(info, on=["system", "row"], validate="many_to_one").sort_values(["setting", *FOLD_KEYS, "row"])


def fold_metrics(pred):
    """Her ayar ve dış kat için ölçütler; basit sıralamalar yalnızca ana ayarda (full) hesaplanır."""
    rows = []
    for (setting, system, repeat, fold), g in pred.groupby(["setting", *FOLD_KEYS], sort=False):
        seed = SEED + repeat * N_SPLITS + fold  # experiment.py ile aynı tohum: eşitlikler aynı biçimde bozulur
        for row in fold_rows(g["numberOfLinesOfCode"], g["defective"], g["proba"].to_numpy(), seed,
                             with_references=setting == "full"):
            rows.append({"setting": setting, "system": system, "repeat": repeat, "fold": fold, **row})
    return pd.DataFrame(rows)


def size_dependence(pred):
    """Her katta tahmin olasılığı ile LOC arasındaki Spearman korelasyonu.

    Input: load_predictions() çıktısı
    Output: ayar ve sistem başına ortalama korelasyon; 'all' sütunu sistem ortalamalarının ortalamasıdır
    """
    rho = (pred.groupby(["setting", *FOLD_KEYS])
               .apply(lambda g: stats.spearmanr(g["proba"], g["numberOfLinesOfCode"])[0])
               .groupby(["setting", "system"]).mean().unstack("system"))
    rho["all"] = rho.mean(axis=1)
    return rho


# -------------------------------- istatistik --------------------------------

def corrected_ttest(a, b):
    """Nadeau ve Bengio (2003) düzeltilmiş yeniden örnekleme t testi (k katlı CV'de test/eğitim = 1/(k-1))."""
    d = np.asarray(a) - np.asarray(b)
    var = d.var(ddof=1) * (1 / len(d) + 1 / (N_SPLITS - 1))
    if var == 0:
        return 1.0
    return 2 * stats.t.sf(abs(d.mean() / np.sqrt(var)), df=len(d) - 1)


def corrected_ci(x, level=0.95):
    """Ortalamanın düzeltilmiş %95 güven aralığının yarı genişliği."""
    x = np.asarray(x)
    se = np.sqrt(x.var(ddof=1) * (1 / len(x) + 1 / (N_SPLITS - 1)))
    return stats.t.ppf((1 + level) / 2, len(x) - 1) * se


def cliffs_delta(a, b):
    """Cliff δ = P(A > B) − P(A < B)."""
    diff = np.subtract.outer(np.asarray(a), np.asarray(b))
    return (np.sum(diff > 0) - np.sum(diff < 0)) / diff.size


def effect_label(delta):
    """Romano vd. (2006) eşikleri."""
    size = abs(delta)
    return "negligible" if size < 0.147 else "small" if size < 0.33 else "medium" if size < 0.474 else "large"


def summary_table(fm):
    """Her ayar, sıralama, sistem ve ölçüt için ortalama, standart sapma ve düzeltilmiş güven aralığı."""
    long = fm.melt(id_vars=["setting", "model", *FOLD_KEYS], var_name="metric").dropna(subset=["value"])
    out = (long.groupby(["setting", "model", "metric", "system"])["value"]
           .agg(mean="mean", std="std", ci=corrected_ci).reset_index())
    overall = out.groupby(["setting", "model", "metric"], as_index=False)["mean"].mean().assign(system="all")
    return pd.concat([out, overall], ignore_index=True)


def compare(fm, family, pairs, metrics):
    """Eşleştirilmiş karşılaştırmalar; Holm düzeltmesi her ölçütte bu ailenin bütün testlerine uygulanır.
        pairs: [(A, B), ...]; A ve B (ayar, sıralama) ikilileridir. Fark A − B olarak verilir.
    """
    
    rows = []
    for metric in metrics:
        block = []
        for (a, b) in pairs:
            for system in SYSTEMS:
                x = fm[(fm.setting == a[0]) & (fm.model == a[1]) & (fm.system == system)].set_index(["repeat", "fold"])
                z = fm[(fm.setting == b[0]) & (fm.model == b[1]) & (fm.system == system)].set_index(["repeat", "fold"])
                x, z = x[metric].align(z[metric], join="inner")
                if x.isna().all() or z.isna().all():
                    continue
                block.append({"family": family, "metric": metric, "system": system, "a": "/".join(a), "b": "/".join(b),
                              "mean_a": x.mean(), "mean_b": z.mean(), "diff": x.mean() - z.mean(),
                              "p": corrected_ttest(x, z), "cliffs_delta": cliffs_delta(x, z)})
        if not block:
            continue
        block = pd.DataFrame(block)
        block["p_holm"] = multipletests(block["p"], method="holm")[1]
        rows.append(block)
    tests = pd.concat(rows, ignore_index=True)
    tests["effect"] = tests["cliffs_delta"].map(effect_label)
    a_wins = np.where(tests["metric"].isin(LOWER_IS_BETTER), tests["diff"] < 0, tests["diff"] > 0)
    word = np.where(tests["metric"].isin(NO_DIRECTION), " higher", " better")  # PII için yön yok
    tests["result"] = np.where(tests["p_holm"] >= 0.05, "tie", pd.Series(np.where(a_wins, "a", "b")) + word)
    return tests


def all_tests(fm):
    full = ("full", "TabPFN")
    learning = [s for s in setting_names() if s.startswith("train-")]
    families = [s for s in setting_names() if s.startswith(("only-", "without-"))]
    return pd.concat([
        compare(fm, "references", [(full, ("full", r)) for r in REFERENCES], ["AUC", "PR-AUC", *EFFORT]),
        compare(fm, "training", [((s, "TabPFN"), full) for s in learning], CLASSICAL + EFFORT),
        compare(fm, "training-vs-references", [((s, "TabPFN"), ("full", r)) for s in learning
                                               for r in ["ManualUp", "ManualDown"]], ["AUC", "PR-AUC", *EFFORT]),
        compare(fm, "features", [((s, "TabPFN"), full) for s in families], CLASSICAL + EFFORT),
        compare(fm, "features-vs-references", [((s, "TabPFN"), ("full", r)) for s in families if s.startswith("only-")
                                               for r in ["ManualUp", "ManualDown"]], ["AUC", "PR-AUC", *EFFORT]),
    ], ignore_index=True)


# -------------------------------- şekiller --------------------------------

def save(fig, name):
    """Şekli makale için PDF (vektör) ve önizleme için PNG olarak kaydeder."""
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def mean_lift_curves(pred, grid=np.linspace(0, 1, 201)):
    """Ana ayarın 250 katı üzerinden ortalama birikimli kazanç (lift) eğrileri; iki çaba modeli için."""

    curves = {"LOC": {}, "class": {}}
    for (system, repeat, fold), g in pred[pred.setting == "full"].groupby(FOLD_KEYS):
        loc = np.maximum(g["numberOfLinesOfCode"].to_numpy(dtype=float), 1)
        target = g["defective"].to_numpy(dtype=float)
        proba = g["proba"].to_numpy()
        tie = np.random.default_rng(SEED + repeat * N_SPLITS + fold).random(len(loc))
        model = rankings(proba, loc, tie)
        for variant, effort in {"LOC": loc, "class": np.ones(len(loc))}.items():
            orders = {"Optimal": np.argsort(-(target / effort), kind="stable"),
                      "TabPFN": model[variant],
                      **{name: order_by(score, tie=tie) for name, score in reference_scores(loc, tie).items()}}
            if variant == "LOC":
                orders["TabPFN (p only)"] = model["LOC-prob"]
            for name, order in orders.items():
                x, y = lift_curve(order, target, effort)
                curves[variant].setdefault(name, []).append(np.interp(grid, x, y))
    return grid, {v: {n: np.mean(c, axis=0) for n, c in d.items()} for v, d in curves.items()}


def draw_lift(pred):
    """Şekil: ortalama birikimli kazanç eğrileri ve %20 bütçe çizgisi."""

    grid, curves = mean_lift_curves(pred)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
    labels = {"TabPFN": "TabPFN (CBS+)", "TabPFN (p only)": "TabPFN (probability only)"}
    for ax, (variant, title, xlabel) in zip(axes, [
            ("LOC", "(a) Effort = lines of code", "Share of LOC inspected"),
            ("class", "(b) Constant effort per class", "Share of classes inspected")]):
        for name in ["Optimal", "TabPFN", "TabPFN (p only)", "ManualUp", "ManualDown", "Random"]:
            if name not in curves[variant]:
                continue
            color, _, line = STYLE[name]
            label = labels.get(name, name)
            ax.plot(grid, curves[variant][name], color=color, linestyle=line, linewidth=1.4 if "TabPFN" in name else 1.0,
                    label=label)
        ax.axvline(BUDGET, color="#555555", linewidth=0.7, linestyle=(0, (4, 3)), label="20% budget")
        ax.set(title=title, xlabel=xlabel, xlim=(0, 1), ylim=(0, 1.02))
        ax.title.set_fontsize(8.5)
        ax.grid(alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("Share of defective classes found")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig_lift_curves")


def present(summary):
    """Sonuçlarda bulunan sistemler (kısmi bir çalıştırmada da şekil çizilebilsin diye)."""
    return [s for s in SYSTEMS if s in set(summary["system"])]


def draw_learning(summary):
    """Şekil: eğitim verisinin payına göre AUC ve Recall@20%; kesikli çizgi, eğitim verisi gerektirmeyen en güçlü
    basit sıralamanın ortalamasıdır."""

    shares = [*[round(100 * f) for f in FRACTIONS], 100]
    settings = [*[f"train-{s}" for s in shares[:-1]], "full"]
    colors = ["#1b9e77", "#e6ab02", "#66a61e", "#e7298a", "#a6761d"]  # basit sıralamaların renklerinden farklı
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    for ax, metric, title in zip(axes, ["AUC", "Recall@20% (LOC)", "Recall@20% (class)"],
                                 ["(a) AUC", "(b) Recall@20%, LOC effort", "(c) Recall@20%, constant effort"]):
        means = []
        for system, color in zip(present(summary), colors):
            values = [summary[(summary.setting == s) & (summary.model == "TabPFN") & (summary.metric == metric)
                              & (summary.system == system)]["mean"].iloc[0] for s in settings]
            means.append(values)
            ax.plot(shares, values, color=color, linewidth=0.8, marker=".", markersize=4, label=SYSTEM_NAMES[system])
        ax.plot(shares, np.mean(means, axis=0), color="black", linewidth=1.8, label="Mean")
        reference = {"AUC": "ManualDown", "Recall@20% (LOC)": "ManualUp", "Recall@20% (class)": "ManualDown"}[metric]
        level = summary[(summary.setting == "full") & (summary.model == reference) & (summary.metric == metric)
                        & (summary.system == "all")]["mean"].iloc[0]
        above = metric == "AUC"  # AUC panelinde çizgi en altta kalır; yazı çizginin üstüne
        ax.axhline(level, color=STYLE[reference][0], linestyle="--", linewidth=1)
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, level - 0.05 * (high - low)), high)  # çizgi eksenin kenarına yapışmasın
        ax.annotate(f"{reference} (mean)", (1, level), xycoords=("axes fraction", "data"), xytext=(0, 2 if above else -3),
                    textcoords="offset points", ha="right", va="bottom" if above else "top", fontsize=6.5,
                    color=STYLE[reference][0])
        ax.set(title=title, xlabel="Training data used (%)", xticks=shares)
        ax.title.set_fontsize(8.5)
        ax.grid(alpha=0.25, linewidth=0.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "fig_learning_curve")


# -------------------------------- ana akış --------------------------------

def main():
    pred = load_predictions()
    fm = fold_metrics(pred)
    fm.to_csv(RESULTS / "fold_metrics.csv", index=False)
    summary = summary_table(fm)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    all_tests(fm).to_csv(RESULTS / "tests.csv", index=False)
    size_dependence(pred).to_csv(RESULTS / "size_dependence.csv")
    times = pd.read_csv(FIT_TIMES)
    times.groupby(["setting", "system"]).agg(n_train=("n_train", "mean"), median_seconds=("seconds", "median")) \
        .reset_index().to_csv(RESULTS / "fit_times_summary.csv", index=False)

    draw_lift(pred)
    draw_learning(summary)

    main_view = summary[(summary.setting == "full") & (summary.system == "all")]
    print(main_view.pivot(index="model", columns="metric", values="mean")
          [["AUC", "PR-AUC", "Popt (LOC)", "Recall@20% (LOC)", "PII@20% (LOC)", "Recall@20% (class)"]].round(3))


if __name__ == "__main__":
    main()
