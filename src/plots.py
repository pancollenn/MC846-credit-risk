"""Visualizações e gráficos de diagnóstico para modelos e avaliação.

MC846 — Aprendizado de Máquina Supervisionado (IC-UNICAMP)
Fase 4 e Fase 5: Curvas ROC, Curvas PR, Viés-Variância e Risco de Bayes
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

# Configuração estética padronizada
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"


PALETTE = {
    "Regressão Logística": "#2b5c8f",
    "Regressão Logística (L2)": "#2b5c8f",
    "Regressão Logística (L1)": "#6baed6",
    "Árvore CART": "#ff7f00",
    "Rede neural MLP": "#8b55a5",
    "Random Forest": "#4daf4a",
    "XGBoost": "#a65628",
    "Gradient Boosting (LightGBM)": "#e41a1c",
}


def plot_comparative_roc_curves(
    evaluations: Sequence[dict[str, Any]],
    y_test: np.ndarray | pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gera gráfico comparativo de Curvas ROC para todos os modelos no conjunto de teste."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    y_test_arr = np.asarray(y_test)

    for ev in evaluations:
        name = ev["model_name"]
        color = PALETTE.get(name, None)
        fpr, tpr, _ = roc_curve(y_test_arr, ev["p_test"])
        ax.plot(
            fpr,
            tpr,
            lw=2,
            color=color,
            label=f"{name} (ROC-AUC = {ev['test_roc_auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="#888888", lw=1.2, linestyle="--", label="Aleatório (AUC = 0.5000)")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)", fontsize=11)
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)", fontsize=11)
    ax.set_title("Comparação de Curvas ROC — Conjunto de Teste Independente", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_comparative_pr_curves(
    evaluations: Sequence[dict[str, Any]],
    y_test: np.ndarray | pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gera gráfico comparativo de Curvas Precision-Recall no conjunto de teste."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    y_test_arr = np.asarray(y_test)
    baseline_rate = y_test_arr.mean()

    for ev in evaluations:
        name = ev["model_name"]
        color = PALETTE.get(name, None)
        precision, recall, _ = precision_recall_curve(y_test_arr, ev["p_test"])
        ax.plot(
            recall,
            precision,
            lw=2,
            color=color,
            label=f"{name} (PR-AUC = {ev['test_pr_auc']:.4f})",
        )

    ax.axhline(
        baseline_rate,
        color="#888888",
        lw=1.2,
        linestyle="--",
        label=f"Taxa Base Incondicional ({baseline_rate*100:.2f}%)",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Sensibilidade / Revocação (Recall)", fontsize=11)
    ax.set_ylabel("Precisão (Precision)", fontsize=11)
    ax.set_title("Comparação de Curvas Precision-Recall — Conjunto de Teste", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_bias_variance_bars(
    evaluations: Sequence[dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gera diagnóstico visual do hiato de generalização (Treino vs Validação vs Teste)."""
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=120)

    models = [ev["model_name"] for ev in evaluations]
    train_scores = [ev["train_roc_auc"] for ev in evaluations]
    val_scores = [ev["val_roc_auc"] for ev in evaluations]
    test_scores = [ev["test_roc_auc"] for ev in evaluations]

    x = np.arange(len(models))
    width = 0.25

    rects1 = ax.bar(x - width, train_scores, width, label="Treino ROC-AUC", color="#4575b4")
    rects2 = ax.bar(x, val_scores, width, label="Validação ROC-AUC", color="#74add1")
    rects3 = ax.bar(x + width, test_scores, width, label="Teste ROC-AUC", color="#f46d43")

    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_title("Desempenho em treino, validação e teste", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, rotation=15, ha="right")
    ax.set_ylim([0.65, 1.0])
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in [rects1, rects2, rects3]:
        for bar in rect:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_cart_depth_analysis(
    depths: Sequence[int],
    train_scores: Sequence[float],
    val_scores: Sequence[float],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota curva de aprendizado em função da profundidade da árvore CART demonstrando overfitting."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)

    ax.plot(depths, train_scores, marker="o", lw=2, color="#2b5c8f", label="Treino ROC-AUC")
    ax.plot(depths, val_scores, marker="s", lw=2, color="#d95f02", label="Validação ROC-AUC")

    best_idx = int(np.argmax(val_scores))
    best_depth = depths[best_idx]
    best_val = val_scores[best_idx]
    ax.axvline(best_depth, color="#4daf4a", linestyle="--", label=f"Profundidade Ótima: {best_depth} (AUC={best_val:.4f})")

    ax.set_xlabel("Profundidade Máxima da Árvore (max_depth)", fontsize=11)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_title("Curva de Validação CART: Transição Underfitting -> Overfitting", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="center right", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_bias_variance_decomposition(
    df_bv: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota a decomposição empírica Viés² vs. Variância (MSE das probabilidades via bootstrap)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120)

    x = np.arange(len(df_bv))
    models = df_bv["Modelo"].tolist()
    bias2 = df_bv["Bias2"].values
    var = df_bv["Variancia"].values
    totals = df_bv["MSE_Total"].values

    ax1.bar(x, bias2, width=0.55, label="Viés² (Bias²)", color="#2b5c8f", edgecolor="black", alpha=0.9)
    ax1.bar(x, var, bottom=bias2, width=0.55, label="Variância", color="#e41a1c", edgecolor="black", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=18, ha="right", fontsize=9.5)
    ax1.set_ylabel("Erro Quadrático Esperado (MSE)", fontsize=10.5)
    ax1.set_title("Decomposição Empírica: Viés² + Variância", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(totals) * 1.18)
    ax1.legend(loc="upper right", fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for i, tot in enumerate(totals):
        ax1.text(i, tot + 0.0008, f"{tot:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars_var = ax2.bar(x, var * 1000.0, width=0.55, color="#e41a1c", edgecolor="black", alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=18, ha="right", fontsize=9.5)
    ax2.set_ylabel("Variância Amostral (× 10⁻³)", fontsize=10.5)
    ax2.set_title("Variância Entre Reamostragens Bootstrap (B = 25)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(var * 1000.0) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, pct in zip(bars_var, df_bv["Pct_Variancia"]):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(var * 1000.0) * 0.02,
            f"{h:.2f}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_bayes_cost_curve(
    sweep_by_model: dict[str, pd.DataFrame],
    tau_star: float = 1 / 11,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota o custo operacional por registro em função do limiar de decisão τ."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=120)

    for model_name, sweep_df in sweep_by_model.items():
        color = PALETTE.get(model_name, None)
        min_idx = sweep_df["cost_per_case"].idxmin()
        min_tau = float(sweep_df.loc[min_idx, "threshold"])
        min_cost = float(sweep_df.loc[min_idx, "cost_per_case"])
        ax.plot(
            sweep_df["threshold"],
            sweep_df["cost_per_case"],
            lw=2,
            color=color,
            label=f"{model_name} (mín={min_cost:.4f} em τ={min_tau:.3f})",
        )

    ax.axvline(tau_star, color="black", linestyle="-", lw=1.6, label=f"Limiar Ótimo de Bayes τ* = 1/11 ({tau_star:.4f})")
    ax.axvline(0.50, color="#666666", linestyle="--", lw=1.4, label="Limiar Ingênuo Simétrico τ = 0,50")
    ax.set_xlabel("Limiar de Decisão (τ)", fontsize=11)
    ax.set_ylabel("Custo Operacional por Tomador ((FP + 10·FN)/N)", fontsize=11)
    ax.set_title("Minimização do Risco de Bayes sob Perdas Assimétricas (FP=1, FN=10)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim([0.01, 0.55])
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig
