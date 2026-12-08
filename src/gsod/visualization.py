"""Moduł wizualizacji (Matplotlib / Seaborn) dla całego projektu GSOD.

Wszystkie funkcje przyjmują wyłącznie małe, wstępnie zagregowane ramki danych
``pandas.DataFrame`` lub słowniki metryk i zapisują gotowe wykresy w wysokiej
rozdzielczości do katalogu ``reports/figures/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.getLogger("matplotlib.category").setLevel(logging.WARNING)

EDA_FEATURE_UNITS_PL = {
    "TEMP": "Średnia temperatura [°F]",
    "DEWP": "Punkt rosy [°F]",
    "SLP": "Ciśnienie na poziomie morza [mb]",
    "WDSP": "Średnia prędkość wiatru [węzły]",
    "VISIB": "Widoczność [mile]",
    "PRCP": "Opad dobowy > 0 [cale]",
}

CLUSTER_FEATURE_LABELS_PL = {
    "mean_temp": "Śr. temp. [°F]",
    "temp_std": "Odch. std. temp. [°F]",
    "annual_temp_amplitude": "Amplituda roczna [°F]",
    "mean_dew_depression": "Depresja p. rosy [°F]",
    "mean_wdsp": "Śr. wiatr [węzły]",
    "mean_prcp": "Śr. opad [cale/dzień]",
    "rain_freq": "Częstość deszczu",
    "snow_freq": "Częstość śniegu",
    "fog_freq": "Częstość mgły",
    "thunder_freq": "Częstość burz",
    "elev_m": "Wysokość [m n.p.m.]",
}


# =============================================================================
# Wykresy EDA (Etap 03: 01..05)
# =============================================================================


def plot_correlation_heatmap(
    corr_pdf: pd.DataFrame,
    title: str,
    output_path: Path,
    dpi: int = 220,
) -> None:
    """Generuje i zapisuje mapę ciepła macierzy korelacji (Pearson / Spearman)."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(13, 10.5))
    mask = np.triu(np.ones_like(corr_pdf, dtype=bool), k=1)
    sns.heatmap(
        corr_pdf,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Współczynnik korelacji"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=16)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(
    hist_pdf: pd.DataFrame,
    stats_pdf: pd.DataFrame,
    output_path: Path,
    dpi: int = 220,
) -> None:
    """Generuje panel 2x3 rozkładów głównych cech z medianą i rozstępem IQR."""
    sns.set_theme(style="whitegrid", context="notebook")
    features = hist_pdf["feature"].unique().tolist()
    stats_idx = stats_pdf.set_index("column")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_flat = axes.flatten()
    palette = sns.color_palette("deep", len(features))

    for ax, feat, color in zip(axes_flat, features, palette):
        sub = hist_pdf[hist_pdf["feature"] == feat]
        widths = (sub["bin_right"] - sub["bin_left"]).values
        ax.bar(
            sub["bin_center"],
            sub["count"] / 1e6,
            width=widths * 0.92,
            color=color,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.4,
        )
        if feat in stats_idx.index and feat != "PRCP":
            med = stats_idx.loc[feat, "median"]
            q25 = stats_idx.loc[feat, "q25"]
            q75 = stats_idx.loc[feat, "q75"]
            ax.axvline(med, color="#d62728", linestyle="-", linewidth=1.8, label=f"Mediana: {med:.1f}")
            ax.axvspan(q25, q75, color="#ff7f0e", alpha=0.16, label=f"IQR: [{q25:.1f}, {q75:.1f}]")
            ax.legend(fontsize=8.5, loc="upper right", frameon=True)
        elif feat == "PRCP":
            ax.text(
                0.97,
                0.92,
                "Tylko dni z PRCP > 0\n(zakres do 99. percentyla)",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
            )

        ax.set_title(EDA_FEATURE_UNITS_PL.get(feat, feat), fontsize=11, fontweight="bold")
        ax.set_xlabel(feat, fontsize=9.5)
        ax.set_ylabel("Liczba obserwacji [mln]", fontsize=9.5)

    for ax in axes_flat[len(features) :]:
        ax.axis("off")

    fig.suptitle(
        "Rozkłady głównych cech meteorologicznych (zakres 1.–99. percentyl, N = 42.49 mln)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance_and_frshtt(
    class_balance_pdf: pd.DataFrame,
    frshtt_pdf: pd.DataFrame,
    target_col: str,
    balance_info: dict[str, Any],
    output_path: Path,
    dpi: int = 220,
) -> None:
    """Generuje wykres zbalansowania klasy docelowej oraz częstości zjawisk FRSHTT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    plot_cb = class_balance_pdf.copy()
    plot_cb["klasa"] = plot_cb[target_col].map({0: "Brak deszczu (0)", 1: "Deszcz (1)"})
    train_label = f"Trening\n(≤{balance_info['temporal_split_train_end_year']})"
    test_label = f"Test\n(>{balance_info['temporal_split_train_end_year']})"
    scope_labels = {
        "all": "Cały zbiór\n(2007–2019)",
        f"train (<={balance_info['temporal_split_train_end_year']})": train_label,
        f"test (>{balance_info['temporal_split_train_end_year']})": test_label,
    }
    plot_cb["zakres"] = plot_cb["scope"].map(scope_labels)

    sns.barplot(
        data=plot_cb,
        x="zakres",
        y="share_pct",
        hue="klasa",
        order=["Cały zbiór\n(2007–2019)", train_label, test_label],
        palette=["#4c72b0", "#dd8452"],
        ax=ax1,
    )
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax1.set_ylim(0, 92)
    ax1.set_title(
        f"Zbalansowanie zmiennej celu '{target_col}'\n"
        f"(stosunek klas 0:1 = {balance_info['imbalance_ratio_neg_to_pos']:.2f}:1)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("Udział obserwacji [%]", fontsize=10)
    ax1.legend(title="Klasa", frameon=True)

    frshtt_sorted = frshtt_pdf.sort_values("positive_pct", ascending=True)
    bars = ax2.barh(
        frshtt_sorted["label_pl"],
        frshtt_sorted["positive_pct"],
        color=sns.color_palette("viridis", len(frshtt_sorted)),
    )
    for bar, (_, row) in zip(bars, frshtt_sorted.iterrows()):
        cnt = int(row["positive_count"])
        cnt_str = f"{cnt / 1e6:.2f} mln" if cnt >= 100_000 else f"{cnt:,}".replace(",", " ")
        pct_str = (
            f"{row['positive_pct']:.3f}%"
            if row["positive_pct"] < 0.1
            else f"{row['positive_pct']:.2f}%"
        )
        ax2.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct_str} ({cnt_str})",
            va="center",
            fontsize=9,
        )
    ax2.set_xlim(0, frshtt_sorted["positive_pct"].max() * 1.38)
    ax2.set_title("Częstość występowania zjawisk pogodowych (FRSHTT)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Odsetek dni z wystąpieniem zjawiska [%]", fontsize=10)
    ax2.set_ylabel("")

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_seasonality_and_trends(
    monthly_pdf: pd.DataFrame,
    yearly_pdf: pd.DataFrame,
    train_end_year: int,
    output_path: Path,
    dpi: int = 220,
) -> None:
    """Generuje panel 2x2 sezonowości miesięcznej (wg półkul) oraz trendów rocznych."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
    months = list(range(1, 13))
    month_names = ["Sty", "Lut", "Mar", "Kwi", "Maj", "Cze", "Lip", "Sie", "Wrz", "Paź", "Lis", "Gru"]

    hemi_palette = {"Northern": "#d62728", "Southern": "#1f77b4", "Global": "#2ca02c"}
    hemi_labels = {
        "Northern": "Półkula północna (LAT ≥ 0)",
        "Southern": "Półkula południowa (LAT < 0)",
        "Global": "Globalnie",
    }

    ax = axes[0, 0]
    for hemi in ["Northern", "Southern", "Global"]:
        sub = monthly_pdf[monthly_pdf["hemisphere"] == hemi].sort_values("month")
        ax.plot(
            sub["month"],
            sub["mean_temp"],
            marker="o",
            linestyle="--" if hemi == "Global" else "-",
            linewidth=2.0,
            color=hemi_palette[hemi],
            label=hemi_labels[hemi],
        )
    ax.set_xticks(months)
    ax.set_xticklabels(month_names)
    ax.set_title("Sezonowość średniej temperatury wg półkul", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Średnia temperatura [°F]")
    ax.legend(fontsize=8.5, frameon=True)

    ax = axes[0, 1]
    sub_glob = monthly_pdf[monthly_pdf["hemisphere"] == "Global"].sort_values("month")
    ax.plot(sub_glob["month"], sub_glob["rain_rate_pct"], marker="o", linewidth=2.0, label="Deszcz (is_rain)")
    ax.plot(sub_glob["month"], sub_glob["snow_rate_pct"], marker="s", linewidth=2.0, label="Śnieg (is_snow)")
    ax.plot(sub_glob["month"], sub_glob["fog_rate_pct"], marker="^", linewidth=2.0, label="Mgła (is_fog)")
    ax.plot(sub_glob["month"], sub_glob["thunder_rate_pct"], marker="d", linewidth=2.0, label="Burza (is_thunder)")
    ax.set_xticks(months)
    ax.set_xticklabels(month_names)
    ax.set_title("Sezonowość zjawisk pogodowych (globalnie)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Odsetek dni ze zjawiskiem [%]")
    ax.legend(fontsize=8.5, frameon=True)

    ax = axes[1, 0]
    colors_bar = ["#4c72b0" if y <= train_end_year else "#dd8452" for y in yearly_pdf["year"]]
    ax.bar(yearly_pdf["year"], yearly_pdf["record_count"] / 1e6, color=colors_bar, alpha=0.88)
    ax.axvline(
        train_end_year + 0.5,
        color="#c44e52",
        linestyle="--",
        linewidth=2.0,
        label=f"Granica podziału: train ≤ {train_end_year} | test > {train_end_year}",
    )
    ax.set_xticks(yearly_pdf["year"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Liczba dziennych obserwacji w latach 2007–2019", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Liczba obserwacji [mln]")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)

    ax = axes[1, 1]
    ax_twin = ax.twinx()
    l1 = ax.plot(
        yearly_pdf["year"],
        yearly_pdf["rain_rate_pct"],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Odsetek dni z deszczem [%]",
    )
    l2 = ax_twin.plot(
        yearly_pdf["year"],
        yearly_pdf["mean_temp"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#d62728",
        label="Średnia temperatura [°F]",
    )
    ax.axvline(train_end_year + 0.5, color="#555555", linestyle=":", linewidth=1.6)
    ax.set_xticks(yearly_pdf["year"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Stabilność odsetka deszczu i temperatury w latach 2007–2019", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Odsetek dni z is_rain [%]", color="#1f77b4")
    ax_twin.set_ylabel("Średnia temperatura [°F]", color="#d62728")
    lines = l1 + l2
    ax.legend(lines, [line.get_label() for line in lines], fontsize=8.5, loc="upper left", frameon=True)

    fig.suptitle(
        "Sezonowość miesięczna oraz stabilność czasowa zbioru NOAA GSOD (2007–2019)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Wykresy Problem 1 — Klasyfikacja (06, 07, 11, 12)
# =============================================================================


def plot_model_comparison(
    metrics_lr: dict[str, Any],
    metrics_gbt: dict[str, Any],
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Generuje porównanie metryk testowych oraz macierze pomyłek LR i GBT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))

    metric_keys = ["roc_auc", "pr_auc", "f1_score", "precision", "recall", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall", "Accuracy"]
    comp_df = pd.DataFrame(
        {
            "Metryka": metric_labels * 2,
            "Wartość": [metrics_lr[k] for k in metric_keys]
            + [metrics_gbt[k] for k in metric_keys],
            "Model": ["LogisticRegression"] * len(metric_keys)
            + ["GBTClassifier"] * len(metric_keys),
        }
    )

    sns.barplot(
        data=comp_df,
        x="Metryka",
        y="Wartość",
        hue="Model",
        palette=["#4c72b0", "#55a868"],
        ax=axes[0],
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_title("Porównanie metryk na zbiorze testowym", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Wartość metryki")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(frameon=True, loc="upper center", ncol=2)

    for ax, title, m in [
        (axes[1], "Confusion Matrix — LogisticRegression", metrics_lr),
        (axes[2], "Confusion Matrix — GBTClassifier", metrics_gbt),
    ]:
        cm = m["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
        row_sums = mat.sum(axis=1, keepdims=True)
        norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)
        annot = np.array(
            [
                [
                    f"{int(mat[i, j]):,}\n({norm[i, j] * 100:.1f}%)".replace(",", " ")
                    for j in range(2)
                ]
                for i in range(2)
            ]
        )
        sns.heatmap(
            norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=["Pred: 0 (Brak)", "Pred: 1 (Deszcz)"],
            yticklabels=["Rzecz: 0 (Brak)", "Rzecz: 1 (Deszcz)"],
            annot_kws={"size": 10},
            ax=ax,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "Problem 1 (Klasyfikacja is_rain) — Porównanie modeli na zbiorze testowym (2016–2019)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(
    lr_coefs: list[dict[str, Any]],
    gbt_importances: list[dict[str, Any]],
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Generuje porównanie współczynników LR oraz ważności cech GBT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))

    lr_df = pd.DataFrame(lr_coefs).head(12).iloc[::-1]
    colors_lr = ["#d62728" if v < 0 else "#1f77b4" for v in lr_df["coefficient"]]
    ax1.barh(lr_df["feature"], lr_df["coefficient"], color=colors_lr, alpha=0.88)
    ax1.axvline(0.0, color="black", linewidth=0.9)
    ax1.set_title(
        "LogisticRegression — Top 12 ustandaryzowanych współczynników\n(niebieski: ↑ szansa deszczu, czerwony: ↓)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Współczynnik modelu (β)")

    gbt_df = pd.DataFrame(gbt_importances).head(12).iloc[::-1]
    ax2.barh(
        gbt_df["feature"],
        gbt_df["importance"],
        color=sns.color_palette("crest", len(gbt_df)),
    )
    ax2.set_title(
        "GBTClassifier — Top 12 najważniejszych cech (Feature Importance)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Ważność cechy")

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_hyperparameter_tuning(
    p1_report: dict[str, Any],
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Generuje wykres wpływu hiperparametrów na walidacyjny PR-AUC dla LR i GBT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    lr_rows = [
        {
            "regParam": c["params"]["regParam"],
            "elasticNetParam": c["params"]["elasticNetParam"],
            "val_pr_auc": c["val_areaUnderPR"],
        }
        for c in p1_report["models"]["logistic_regression"]["all_configs"]
    ]
    lr_df = pd.DataFrame(lr_rows).sort_values(["elasticNetParam", "regParam"])
    en_palette = {0.0: "#1f77b4", 0.5: "#ff7f0e", 1.0: "#2ca02c"}

    for en_val, grp in lr_df.groupby("elasticNetParam"):
        lbl = f"elasticNetParam = {en_val:.1f} ({'L2 Ridge' if en_val == 0.0 else 'ElasticNet'})"
        ax1.plot(
            grp["regParam"].astype(str),
            grp["val_pr_auc"],
            marker="o",
            linewidth=2.3,
            markersize=8,
            color=en_palette.get(en_val, "#333333"),
            label=lbl,
        )
        for _, r in grp.iterrows():
            ax1.annotate(
                f"{r['val_pr_auc']:.4f}",
                (str(r["regParam"]), r["val_pr_auc"]),
                textcoords="offset points",
                xytext=(0, 8 if en_val == 0.0 else -15),
                ha="center",
                fontsize=8.5,
            )
    best_lr = lr_df.loc[lr_df["val_pr_auc"].idxmax()]
    ax1.scatter(
        [str(best_lr["regParam"])],
        [best_lr["val_pr_auc"]],
        s=190,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=2.2,
        zorder=5,
        label=f"Najlepsza: reg={best_lr['regParam']}, en={best_lr['elasticNetParam']}",
    )
    ax1.set_ylim(lr_df["val_pr_auc"].min() - 0.012, lr_df["val_pr_auc"].max() + 0.012)
    ax1.set_title("LogisticRegression — wpływ regParam i elasticNetParam", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Parametr regularyzacji (regParam)")
    ax1.set_ylabel("Walidacyjny PR-AUC (areaUnderPR)")
    ax1.legend(frameon=True, fontsize=8.5, loc="lower left")

    gbt_rows = [
        {
            "maxIter": int(c["params"]["maxIter"]),
            "maxDepth": int(c["params"]["maxDepth"]),
            "stepSize": float(c["params"]["stepSize"]),
            "val_pr_auc": c["val_areaUnderPR"],
        }
        for c in p1_report["models"]["gbt_classifier"]["all_configs"]
    ]
    gbt_df = pd.DataFrame(gbt_rows).sort_values(["maxDepth", "maxIter"])
    depth_palette = {4: "#4c72b0", 6: "#55a868", 8: "#c44e52"}

    for depth_val, grp in gbt_df.groupby("maxDepth"):
        ax2.plot(
            grp["maxIter"].astype(str),
            grp["val_pr_auc"],
            marker="s",
            linewidth=2.3,
            markersize=8,
            color=depth_palette.get(depth_val, "#333333"),
            label=f"maxDepth = {depth_val}",
        )
        for _, r in grp.iterrows():
            ax2.annotate(
                f"{r['val_pr_auc']:.4f}",
                (str(int(r["maxIter"])), r["val_pr_auc"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
            )
    best_gbt = gbt_df.loc[gbt_df["val_pr_auc"].idxmax()]
    ax2.scatter(
        [str(int(best_gbt["maxIter"]))],
        [best_gbt["val_pr_auc"]],
        s=190,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=2.2,
        zorder=5,
        label=f"Najlepsza: iter={int(best_gbt['maxIter'])}, depth={int(best_gbt['maxDepth'])}",
    )
    ax2.set_ylim(gbt_df["val_pr_auc"].min() - 0.015, gbt_df["val_pr_auc"].max() + 0.015)
    ax2.set_title("GBTClassifier — wpływ maxIter i maxDepth (stepSize=0.1)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Liczba drzew / iteracji (maxIter)")
    ax2.set_ylabel("Walidacyjny PR-AUC (areaUnderPR)")
    ax2.legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Problem 1 — Wpływ hiperparametrów w procesie walidacji (TrainValidationSplit, 10 konfiguracji)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    lr_curve: pd.DataFrame,
    gbt_curve: pd.DataFrame,
    lr_metrics: dict[str, Any],
    gbt_metrics: dict[str, Any],
    pos_baseline: float,
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Generuje porównanie krzywych ROC i Precision-Recall dla odtworzonych modeli."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0))

    ax1.plot(
        lr_curve["fpr"],
        lr_curve["tpr"],
        linewidth=2.4,
        color="#4c72b0",
        label=f"LogisticRegression (ROC-AUC = {lr_metrics['roc_auc']:.4f})",
    )
    ax1.plot(
        gbt_curve["fpr"],
        gbt_curve["tpr"],
        linewidth=2.6,
        color="#55a868",
        label=f"GBTClassifier (ROC-AUC = {gbt_metrics['roc_auc']:.4f})",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.4, label="Klasyfikator losowy (0.5000)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_title("Krzywa ROC (Receiver Operating Characteristic)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (Recall / TPR)")
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax2.plot(
        lr_curve["recall"],
        lr_curve["precision"],
        linewidth=2.4,
        color="#4c72b0",
        label=f"LogisticRegression (PR-AUC = {lr_metrics['pr_auc']:.4f})",
    )
    ax2.plot(
        gbt_curve["recall"],
        gbt_curve["precision"],
        linewidth=2.6,
        color="#55a868",
        label=f"GBTClassifier (PR-AUC = {gbt_metrics['pr_auc']:.4f})",
    )
    ax2.axhline(
        pos_baseline,
        linestyle="--",
        color="gray",
        linewidth=1.4,
        label=f"Baseline (częstość klasy 1 = {pos_baseline:.4f})",
    )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Krzywa Precision-Recall (kluczowa dla klas niezbalansowanych)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall (Czułość)")
    ax2.set_ylabel("Precision (Precyzja)")
    ax2.legend(loc="lower left", frameon=True, fontsize=9.5)

    fig.suptitle(
        "Problem 1 (Klasyfikacja is_rain) — Krzywe ROC i PR odtworzone z zapisanych modeli (N = 13.20 mln)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Wykresy Problem 2 — Grupowanie stref klimatycznych (08, 09, 10)
# =============================================================================


def plot_elbow_and_silhouette(
    grid_pdf: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Rysuje porównanie metody łokcia (WSSSE) oraz Silhouette Score dla KMeans i BisectingKMeans."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6))

    palette = {"KMeans": "#1f77b4", "BisectingKMeans": "#ff7f0e"}
    markers = {"KMeans": "o", "BisectingKMeans": "s"}

    for algo in ["KMeans", "BisectingKMeans"]:
        sub = grid_pdf[grid_pdf["algorithm"] == algo].sort_values("k")
        ax1.plot(
            sub["k"],
            sub["training_cost"] / 1e3,
            marker=markers[algo],
            linewidth=2.3,
            markersize=7.5,
            color=palette[algo],
            label=algo,
        )
        ax2.plot(
            sub["k"],
            sub["silhouette_score"],
            marker=markers[algo],
            linewidth=2.3,
            markersize=7.5,
            color=palette[algo],
            label=algo,
        )
        for _, r in sub.iterrows():
            ax2.annotate(
                f"{r['silhouette_score']:.3f}",
                (r["k"], r["silhouette_score"]),
                textcoords="offset points",
                xytext=(0, 8 if algo == "KMeans" else -15),
                ha="center",
                fontsize=8.5,
                color=palette[algo],
            )

    ax1.set_xticks(sorted(grid_pdf["k"].unique()))
    ax1.set_title("Metoda łokcia — koszt wewnętrzny (WSSSE)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Liczba klastrów (k)")
    ax1.set_ylabel("WSSSE / trainingCost [tys.]")
    ax1.legend(frameon=True)

    ax2.set_xticks(sorted(grid_pdf["k"].unique()))
    ax2.set_ylim(
        max(0.0, grid_pdf["silhouette_score"].min() - 0.06),
        min(1.0, grid_pdf["silhouette_score"].max() + 0.07),
    )
    ax2.set_title("Jakość podziału — Silhouette Score (wyżej = lepiej)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Liczba klastrów (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend(frameon=True)

    fig.suptitle(
        "Problem 2 (Grupowanie stacji klimatycznych) — Dobór liczby klastrów k = 3..8",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_profiles_heatmap(
    profiles_pdf: pd.DataFrame,
    feature_cols: list[str],
    algo_name: str,
    best_k: int,
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Rysuje mapę ciepła ustandaryzowanych profili klastrów (z-score) oraz liczności stacji."""
    sns.set_theme(style="white", context="notebook")
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(17, max(5.2, 0.9 * len(profiles_pdf) + 2.2)),
        gridspec_kw={"width_ratios": [3.2, 1.1]},
    )

    raw_mat = profiles_pdf[feature_cols].copy()
    z_mat = (raw_mat - raw_mat.mean()) / raw_mat.std().replace(0, 1.0)
    z_mat.index = [
        f"K{int(r['cluster_id'])}: {r['climate_label']}" for _, r in profiles_pdf.iterrows()
    ]
    z_mat.columns = [CLUSTER_FEATURE_LABELS_PL.get(c, c) for c in feature_cols]

    annot_mat = pd.DataFrame(index=z_mat.index, columns=z_mat.columns, dtype=object)
    for idx_i, (_, row) in enumerate(profiles_pdf.iterrows()):
        for col_j, c in enumerate(feature_cols):
            val = row[c]
            if c.endswith("_freq"):
                annot_mat.iloc[idx_i, col_j] = f"{val * 100:.1f}%"
            elif c == "elev_m":
                annot_mat.iloc[idx_i, col_j] = f"{val:.0f}m"
            elif c == "mean_prcp":
                annot_mat.iloc[idx_i, col_j] = f"{val:.3f}"
            else:
                annot_mat.iloc[idx_i, col_j] = f"{val:.1f}"

    sns.heatmap(
        z_mat,
        annot=annot_mat,
        fmt="",
        cmap="coolwarm",
        center=0.0,
        vmin=-2.0,
        vmax=2.0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.85, "label": "Odchylenie od średniej klastrów (z-score)"},
        annot_kws={"size": 8.5},
        ax=ax1,
    )
    ax1.set_title(
        f"Profile klimatyczne klastrów ({algo_name}, k={best_k})\n(wartości w komórkach = średnie rzeczywiste)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=35, ha="right")
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

    sns.set_theme(style="whitegrid", context="notebook")
    y_pos = np.arange(len(profiles_pdf))
    bars = ax2.barh(
        y_pos,
        profiles_pdf["station_count"],
        color=sns.color_palette("tab10", len(profiles_pdf)),
        alpha=0.88,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"K{int(c)}" for c in profiles_pdf["cluster_id"]])
    ax2.invert_yaxis()
    for bar, (_, r) in zip(bars, profiles_pdf.iterrows()):
        ax2.text(
            bar.get_width() + profiles_pdf["station_count"].max() * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(r['station_count']):,} ({r['station_share_pct']:.1f}%)".replace(",", " "),
            va="center",
            fontsize=9,
        )
    ax2.set_xlim(0, profiles_pdf["station_count"].max() * 1.42)
    ax2.set_title("Liczba stacji w klastrach", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Liczba stacji")

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_climate_world_map(
    stations_geo_pdf: pd.DataFrame,
    profiles_pdf: pd.DataFrame,
    algo_name: str,
    best_k: int,
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Rysuje mapę świata stacji pogodowych pokolorowaną wg odkrytych stref klimatycznych."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(16, 8.2))

    label_map = {
        int(r["cluster_id"]): f"K{int(r['cluster_id'])}: {r['climate_label']} ({int(r['station_count'])})"
        for _, r in profiles_pdf.iterrows()
    }
    ordered_ids = [int(c) for c in profiles_pdf["cluster_id"]]
    palette = sns.color_palette("tab10", len(ordered_ids))

    for cid, color in zip(ordered_ids, palette):
        sub = stations_geo_pdf[stations_geo_pdf["prediction"] == cid]
        ax.scatter(
            sub["LON"],
            sub["LAT"],
            s=9,
            alpha=0.68,
            color=color,
            edgecolors="none",
            rasterized=True,
            label=label_map[cid],
        )

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(23.5, color="gray", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.axhline(-23.5, color="gray", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Długość geograficzna (LON) [°]", fontsize=10.5)
    ax.set_ylabel("Szerokość geograficzna (LAT) [°]", fontsize=10.5)
    ax.set_title(
        f"Walidacja geograficzna klastrów klimatycznych ({algo_name}, k={best_k}, N={len(stations_geo_pdf):,} stacji)\n"
        "Uwaga: współrzędne LAT/LON NIE były używane podczas grupowania",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        title="Odkryte klastry klimatyczne",
        loc="lower left",
        fontsize=9,
        markerscale=2.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
