"""MC846 — Predição de Risco de Crédito (Give Me Some Credit)
Pipeline Principal: Carregamento, Sanitização, Otimização de Hiperparâmetros,
Avaliação Comparativa de Modelos, Decomposição Viés-Variância, Calibração,
Risco de Bayes, Interpretabilidade e Exportação de Relatórios.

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
matplotlib.use("Agg")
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
    compute_bias_variance_decomposition,
    evaluate_fitted_model,
    evaluate_post_hoc_calibration,
    evaluate_threshold_sweep,
    tune_model_hyperparameters,
)
from src.models import (
    RANDOM_STATE,
    get_model_pipeline,
    get_param_grid,
    list_available_models,
)
from src.plots import (
    plot_bayes_cost_curve,
    plot_bias_variance_bars,
    plot_bias_variance_decomposition,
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
    print("=" * 75)
    print("  MC846 — APRENDIZADO DE MÁQUINA SUPERVISIONADO (IC-UNICAMP)")
    print("  Pipeline Principal: Protocolo Experimental e Teste de Ensembles")
    print("=" * 75)

    # -----------------------------------------------------------------------
    # 1. Carregamento e Preparação dos Dados
    # -----------------------------------------------------------------------
    print("\n[Etapa 1/8] Carregando e particionando dados (Fases 1 e 4)...")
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
    print("\n[Etapa 2/8] Afinação sistemática de hiperparâmetros (5-Fold CV no Treino)...")

    display_names = {
        "logistic_regression": "Regressão Logística (L2)",
        "logistic_regression_l1": "Regressão Logística (L1)",
        "decision_tree": "Árvore CART",
        "mlp": "Rede neural MLP",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "gradient_boosting": "Gradient Boosting (LightGBM)",
    }

    n_iter_map = {
        "logistic_regression": 5,
        "logistic_regression_l1": 5,
        "decision_tree": 8,
        "mlp": 6,
        "random_forest": 5,
        "xgboost": 6,
        "gradient_boosting": 8,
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

        clf = best_pipe.named_steps["classifier"]
        n_iter_attr = getattr(clf, "n_iter_", None)
        if isinstance(n_iter_attr, np.ndarray):
            n_iter_attr = int(n_iter_attr[0])

        tuning_summaries.append({
            "model": d_name,
            "best_cv_auc": cv_score,
            "search_seconds": elapsed,
            "fit_seconds": fit_seconds,
            "median_inference_ms": float(np.median(latencies)),
            "iterations": n_iter_attr,
            "best_params": best_params,
        })
        print(f"     [OK] 5-Fold CV ROC-AUC: {cv_score:.4f} (busca: {elapsed:.1f}s | ajuste: {fit_seconds:.2f}s)")

    # -----------------------------------------------------------------------
    # 3. Avaliação Rigorosa nos Conjuntos de Validação e Teste
    # -----------------------------------------------------------------------
    print("\n[Etapa 3/8] Avaliando modelos afinados na partição independente de Teste...")
    validation_auc = {
        key: roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        for key, model in best_models.items()
    }
    champion = max(validation_auc, key=validation_auc.get)
    print(f"  -> Campeão pela ROC-AUC de validação: {display_names[champion]} ({validation_auc[champion]:.4f})")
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
        print(
            f"  -> {d_name:<28}: Val AUC={ev['val_roc_auc']:.4f} | Teste AUC={ev['test_roc_auc']:.4f} "
            f"| PR-AUC={ev['test_pr_auc']:.4f} | Brier={ev['test_brier_score']:.4f} | ECE={ev['test_ece']:.4f}"
        )

    # -----------------------------------------------------------------------
    # 4. Experimento Mecanístico CART + Decomposição Empírica Viés-Variância
    # -----------------------------------------------------------------------
    print("\n[Etapa 4/8] Experimento de profundidade (CART) e decomposição Viés²-Variância...")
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

    bv_models = {
        "CART (Profunda d=16)": get_model_pipeline("decision_tree", max_depth=16, min_samples_leaf=5),
        "CART (Afinada)": best_models["decision_tree"],
        "Logística (L2)": best_models["logistic_regression"],
        "Random Forest": best_models["random_forest"],
        "XGBoost": best_models["xgboost"],
        "LightGBM": best_models["gradient_boosting"],
    }
    print("  -> Executando decomposição empírica Viés² + Variância (B=25 bootstraps)...")
    df_bv = compute_bias_variance_decomposition(bv_models, X_train, y_train, X_val, y_val, n_bootstraps=25)
    df_bv.to_csv(REPORTS_DIR / "02_bias_variance_decomposition.csv", index=False)
    print(df_bv.to_string(index=False))

    # -----------------------------------------------------------------------
    # 5. Geração de Gráficos Comparativos e Curva de Risco de Bayes
    # -----------------------------------------------------------------------
    print("\n[Etapa 5/8] Gerando figuras e diagnósticos em reports/...")
    fig_roc = plot_comparative_roc_curves(evaluations, y_test, save_path=REPORTS_DIR / "02_roc_curves.png")
    fig_pr = plot_comparative_pr_curves(evaluations, y_test, save_path=REPORTS_DIR / "02_pr_curves.png")
    fig_bv = plot_bias_variance_bars(evaluations, save_path=REPORTS_DIR / "02_bias_variance_gap.png")
    fig_bv_decomp = plot_bias_variance_decomposition(df_bv, save_path=REPORTS_DIR / "02_bias_variance_decomposition.png")
    fig_depth = plot_cart_depth_analysis(depths, cart_train_scores, cart_val_scores, save_path=REPORTS_DIR / "02_cart_depth_curve.png")

    sweep_models = {
        ev["model_name"]: evaluate_threshold_sweep(y_test, ev["p_test"], c_fp=1.0, c_fn=10.0)
        for ev in evaluations
        if ev["model_name"] in (
            "Regressão Logística (L2)",
            "Árvore CART",
            "Random Forest",
            "XGBoost",
            "Gradient Boosting (LightGBM)",
        )
    }
    fig_bayes = plot_bayes_cost_curve(sweep_models, tau_star=1 / 11, save_path=REPORTS_DIR / "02_bayes_cost_curve.png")
    sweep_concat = pd.concat([df.assign(model=m) for m, df in sweep_models.items()], ignore_index=True)
    sweep_concat.to_csv(REPORTS_DIR / "02_bayes_cost_sweep.csv", index=False)

    for figure in (fig_roc, fig_pr, fig_bv, fig_bv_decomp, fig_depth, fig_bayes):
        plt.close(figure)

    # -----------------------------------------------------------------------
    # 6. Consolidação de Tabelas, Bootstrap e Calibração Pós-Ajuste
    # -----------------------------------------------------------------------
    print("\n[Etapa 6/8] Consolidando tabelas, bootstrap e calibração pós-ajuste...")
    df_comparison = build_comparison_dataframe(evaluations)
    df_comparison.to_csv(REPORTS_DIR / "02_model_comparison.csv", index=False)

    df_calibration = evaluate_post_hoc_calibration(
        best_models, display_names, X_val, y_val, X_test, y_test
    )
    df_calibration.to_csv(REPORTS_DIR / "02_calibration_comparison.csv", index=False)

    report_lines = [
        "=" * 80,
        "  TABELA CONSOLIDADA DE RESULTADOS — MC846",
        "  Dataset: Give Me Some Credit | Partição de Teste Independente (N=22.500)",
        "=" * 80,
        "",
        df_comparison.to_string(index=False),
        "",
        "-" * 80,
        "HIPERPARÂMETROS ÓTIMOS SELECIONADOS VIA 5-FOLD CV:",
        "-" * 80,
    ]
    for ts in tuning_summaries:
        report_lines.append(f"* {ts['model']} (CV ROC-AUC: {ts['best_cv_auc']:.4f}):")
        for k, v in ts["best_params"].items():
            report_lines.append(f"    - {k}: {v}")

    report_text = "\n".join(report_lines)
    (REPORTS_DIR / "02_model_comparison.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    pd.DataFrame(tuning_summaries).to_csv(REPORTS_DIR / "02_tuning.csv", index=False)
    decisions = [
        {"model": evaluation["model_name"], **row}
        for evaluation in evaluations
        for row in evaluation["decision"]
    ]
    pd.DataFrame(decisions).to_csv(REPORTS_DIR / "02_decisions.csv", index=False)
    bootstrap_comparison(evaluations, y_test).to_csv(REPORTS_DIR / "02_bootstrap.csv", index=False)

    print("\n[Etapa 7/8] Resultado da Calibração Pós-Ajuste (Val -> Teste):")
    print(df_calibration.to_string(index=False))

    # -----------------------------------------------------------------------
    # 8. Análises Avançadas (Sensibilidade, Calibração, MDA, Coefs e PDP)
    # -----------------------------------------------------------------------
    print("\n[Etapa 8/8] Executando diagnósticos aprofundados de sensibilidade e interpretabilidade...")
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
