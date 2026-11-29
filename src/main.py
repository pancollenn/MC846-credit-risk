"""MC846 — Predição de Risco de Crédito (Give Me Some Credit)
Pipeline Principal: Carregamento, Sanitização, Otimização de Hiperparâmetros,
Avaliação Comparativa de Modelos, Diagnóstico de Viés-Variância e Exportação de Relatórios.

Execução:
  uv run python src/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Garante que a raiz do projeto esteja no sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import time
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data import TARGET_COL, clean, load_raw, sanity_report, split
from src.sanitization import evaluate_naive_baseline, format_sanity_report
from src.evaluate import (
    bootstrap_comparison,
    build_comparison_dataframe,
    evaluate_fitted_model,
    tune_model_hyperparameters,
)
from src.models import (
    RANDOM_STATE,
    get_model_pipeline,
    get_param_grid,
    list_available_models,
)
from src.plots import (
    plot_bias_variance_bars,
    plot_cart_depth_analysis,
    plot_comparative_pr_curves,
    plot_comparative_roc_curves,
)
from src.sensitivity import (
    run_feature_importance_and_pdp,
    run_hyperparameter_sensitivity,
    run_reliability_diagram,
)

REPORTS_DIR = Path("reports")


def run_pipeline() -> None:
    print("=" * 70)
    print("  MC846 — APRENDIZADO DE MÁQUINA SUPERVISIONADO (IC-UNICAMP)")
    print("  Pipeline Principal: Protocolo Experimental e Teste de Ensembles")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # 1. Carregamento e Preparação dos Dados
    # -----------------------------------------------------------------------
    print("\n[Etapa 1/6] Carregando e particionando dados (Fases 1 e 4)...")
    t0 = time.time()
    raw = load_raw()
    train_df, val_df, test_df = split(clean(raw))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = evaluate_naive_baseline(train_df, val_df, test_df)
    (REPORTS_DIR / "01_sanidade_report.txt").write_text(
        format_sanity_report(sanity_report(raw), baseline), encoding="utf-8"
    )
    pd.DataFrame([baseline]).to_csv(REPORTS_DIR / "01_baseline.csv", index=False)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    print(f"  -> Treino:    {len(X_train):,} instâncias ({100 * len(X_train) / len(raw):.1f}%) | Positivos: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
    print(f"  -> Validação: {len(X_val):,} instâncias ({100 * len(X_val) / len(raw):.1f}%) | Positivos: {y_val.sum():,} ({y_val.mean()*100:.2f}%)")
    print(f"  -> Teste:     {len(X_test):,} instâncias ({100 * len(X_test) / len(raw):.1f}%) | Positivos: {y_test.sum():,} ({y_test.mean()*100:.2f}%)")
    print(f"  -> Concluído em {time.time() - t0:.2f}s (sem data leakage).")

    # -----------------------------------------------------------------------
    # 2. Afinação Sistemática de Hiperparâmetros (5-Fold Stratified CV)
    # -----------------------------------------------------------------------
    print("\n[Etapa 2/6] Afinação sistemática de hiperparâmetros (5-Fold CV no Treino)...")
    
    display_names = {
        "logistic_regression": "Regressão Logística",
        "decision_tree": "Árvore CART",
        "mlp": "Rede neural MLP",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting (LightGBM)",
    }

    n_iter_map = {
        "logistic_regression": 4,
        "decision_tree": 6,
        "mlp": 6,
        "random_forest": 4,
        "gradient_boosting": 6,
    }

    best_models: dict[str, Pipeline] = {}
    tuning_summaries: list[dict[str, Any]] = []

    for model_key in list_available_models():
        d_name = display_names[model_key]
        print(f"  -> Otimizando {d_name}...")
        raw_pipe = get_model_pipeline(model_key)
        grid = get_param_grid(model_key)
        
        best_pipe, best_params, cv_score, elapsed, fit_seconds = tune_model_hyperparameters(
            pipeline=raw_pipe,
            param_grid=grid,
            X_train=X_train,
            y_train=y_train,
            n_iter=n_iter_map.get(model_key, 6),
            cv_splits=5,
            random_state=RANDOM_STATE,
        )
        best_models[model_key] = best_pipe
        sample = X_val.iloc[:1]
        best_pipe.predict_proba(sample)
        latencies = []
        for _ in range(30):
            start = time.perf_counter()
            best_pipe.predict_proba(sample)
            latencies.append((time.perf_counter() - start) * 1000)
        tuning_summaries.append({
            "model": d_name,
            "best_cv_auc": cv_score,
            "search_seconds": elapsed,
            "fit_seconds": fit_seconds,
            "median_inference_ms": float(np.median(latencies)),
            "iterations": getattr(best_pipe.named_steps["classifier"], "n_iter_", None),
            "best_params": best_params,
        })
        print(f"     [OK] 5-Fold CV ROC-AUC: {cv_score:.4f} (em {elapsed:.1f}s)")

    # -----------------------------------------------------------------------
    # 3. Avaliação Rigorosa nos Conjuntos de Validação e Teste
    # -----------------------------------------------------------------------
    print("\n[Etapa 3/6] Avaliando modelos afinados na partição independente de Teste...")
    validation_auc = {
        key: roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        for key, model in best_models.items()
    }
    # Empates exatos preservam a ordem declarada em MODEL_BUILDERS.
    champion = max(validation_auc, key=validation_auc.get)
    print(f"  -> Campeão pela ROC-AUC de validação: {display_names[champion]}")
    (REPORTS_DIR / "02_champion.txt").write_text(champion, encoding="utf-8")
    evaluations: list[dict[str, Any]] = []

    for model_key, fitted_model in best_models.items():
        d_name = display_names[model_key]
        ev = evaluate_fitted_model(
            model=fitted_model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            model_name=d_name,
        )
        evaluations.append(ev)
        print(f"  -> {d_name:<28}: Val ROC-AUC = {ev['val_roc_auc']:.4f} | Teste ROC-AUC = {ev['test_roc_auc']:.4f} | Teste PR-AUC = {ev['test_pr_auc']:.4f}")

    # -----------------------------------------------------------------------
    # 4. Experimento Mecanístico CART: Transição Underfitting -> Overfitting
    # -----------------------------------------------------------------------
    print("\n[Etapa 4/6] Executando experimento de sensibilidade à profundidade (CART)...")
    depths = [2, 3, 4, 6, 8, 10, 14, 18, 22]
    cart_train_scores: list[float] = []
    cart_val_scores: list[float] = []

    for depth in depths:
        cart = get_model_pipeline("decision_tree", max_depth=depth, min_samples_leaf=10)
        cart.fit(X_train, y_train)
        cart_train_scores.append(float(roc_auc_score(y_train, cart.predict_proba(X_train)[:, 1])))
        cart_val_scores.append(float(roc_auc_score(y_val, cart.predict_proba(X_val)[:, 1])))

    pd.DataFrame({"depth": depths, "train_auc": cart_train_scores, "val_auc": cart_val_scores}).to_csv(
        REPORTS_DIR / "02_cart_depth.csv", index=False
    )

    print("     [OK] Curvas de treino e validação computadas para 9 profundidades.")

    # -----------------------------------------------------------------------
    # 5. Geração de Gráficos e Visualizações Comparativas
    # -----------------------------------------------------------------------
    print("\n[Etapa 5/6] Gerando figuras e diagnósticos em reports/...")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig_roc = plot_comparative_roc_curves(evaluations, y_test, save_path=REPORTS_DIR / "02_roc_curves.png")
    fig_pr = plot_comparative_pr_curves(evaluations, y_test, save_path=REPORTS_DIR / "02_pr_curves.png")
    fig_bv = plot_bias_variance_bars(evaluations, save_path=REPORTS_DIR / "02_bias_variance_gap.png")
    fig_depth = plot_cart_depth_analysis(depths, cart_train_scores, cart_val_scores, save_path=REPORTS_DIR / "02_cart_depth_curve.png")

    print("  -> reports/02_roc_curves.png")
    print("  -> reports/02_pr_curves.png")
    print("  -> reports/02_bias_variance_gap.png")
    print("  -> reports/02_cart_depth_curve.png")

    # -----------------------------------------------------------------------
    # 6. Consolidação e Exportação dos Resultados
    # -----------------------------------------------------------------------
    print("\n[Etapa 6/6] Consolidando tabela comparativa de resultados...")
    df_comparison = build_comparison_dataframe(evaluations)
    csv_path = REPORTS_DIR / "02_model_comparison.csv"
    df_comparison.to_csv(csv_path, index=False)
    print(f"  -> Tabela salva em: {csv_path}")

    # Monta relatório textual
    report_lines = [
        "=" * 75,
        "  TABELA CONSOLIDADA DE RESULTADOS — FASE 4 E FASE 5 (MC846)",
        "  Dataset: Give Me Some Credit | Partição de Teste Independente (N=22.500)",
        "=" * 75,
        "",
        df_comparison.to_string(index=False),
        "",
        "-" * 75,
        "HIPERPARÂMETROS ÓTIMOS SELECIONADOS VIA 5-FOLD CV:",
        "-" * 75,
    ]
    for ts in tuning_summaries:
        report_lines.append(f"* {ts['model']} (CV ROC-AUC: {ts['best_cv_auc']:.4f}):")
        for k, v in ts["best_params"].items():
            report_lines.append(f"    - {k}: {v}")

    report_text = "\n".join(report_lines)
    txt_path = REPORTS_DIR / "02_model_comparison.txt"
    txt_path.write_text(report_text, encoding="utf-8")
    print(f"  -> Resumo textual salvo em: {txt_path}")

    print("\n" + report_text)
    pd.DataFrame(tuning_summaries).to_csv(REPORTS_DIR / "02_tuning.csv", index=False)
    decisions = [
        {"model": evaluation["model_name"], **row}
        for evaluation in evaluations
        for row in evaluation["decision"]
    ]
    pd.DataFrame(decisions).to_csv(REPORTS_DIR / "02_decisions.csv", index=False)
    bootstrap_comparison(evaluations, y_test).to_csv(REPORTS_DIR / "02_bootstrap.csv", index=False)
    for figure in (fig_roc, fig_pr, fig_bv, fig_depth):
        plt.close(figure)

    # -----------------------------------------------------------------------
    # 7. Análises Avançadas da Fase 5 e Fase 6 (Sensibilidade, Calibração, PDP)
    # -----------------------------------------------------------------------
    print("\n[Etapa Extra] Executando diagnósticos aprofundados (Fases 5 e 6)...")
    run_hyperparameter_sensitivity(X_train, y_train, X_val, y_val, reports_dir=REPORTS_DIR)
    run_feature_importance_and_pdp(best_models, X_val, y_val, champion=champion, reports_dir=REPORTS_DIR)
    run_reliability_diagram(best_models, X_test, y_test, champion=champion, reports_dir=REPORTS_DIR)

    print("\n" + "=" * 75)
    print("  PIPELINE EXECUTADO COM SUCESSO! Consulte os resultados em reports/.")
    print("=" * 75)


def main() -> None:
    with threadpool_limits(limits=4):
        run_pipeline()


if __name__ == "__main__":
    main()
