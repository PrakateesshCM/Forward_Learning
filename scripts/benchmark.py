"""FBER benchmark: multi-seed grid search, K=1 ablation, and standard baselines.

Protocol per (dataset, seed):
  1. Stratified 60/20/20 split.
  2. Grid search FBER over experts x hidden x lambda, selected on VALIDATION accuracy.
  3. Retrain the best config on train+val, report TEST accuracy.
  4. Baselines (default hyperparameters) are trained on train+val, tested on TEST.
Results are saved under results/ and summarized as mean +- std over seeds.
"""
import sys
import os
import time
import itertools
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.datasets import (load_iris, load_wine, load_breast_cancer, load_digits,
                              make_moons, make_circles, make_classification)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from fber.network import FBERNetwork
from fber.utils import get_splits

SEEDS = [0, 1, 2, 3, 4]
EXPERTS_GRID = [1, 2, 3, 5]      # K=1 is the no-routing ablation
HIDDEN_GRID = [32, 64, 128]
LAM_GRID = [1e-3, 1e-2, 1e-1]


def make_datasets():
    return [
        ("Iris", load_iris(return_X_y=True)),
        ("Wine", load_wine(return_X_y=True)),
        ("Breast Cancer", load_breast_cancer(return_X_y=True)),
        ("Digits", load_digits(return_X_y=True)),
        ("Make Moons", make_moons(n_samples=1000, noise=0.1, random_state=42)),
        ("Make Circles", make_circles(n_samples=1000, noise=0.05, factor=0.5, random_state=42)),
        ("Multimodal (3 clusters/class)", make_classification(
            n_samples=1000, n_features=10, n_informative=6, n_redundant=0,
            n_classes=2, n_clusters_per_class=3, class_sep=1.5, random_state=42)),
    ]


def baselines(seed):
    return {
        "LogReg": LogisticRegression(max_iter=2000),
        "RidgeClassifier": RidgeClassifier(),
        "SVM-RBF": SVC(kernel="rbf", random_state=seed),
    }


def run():
    os.makedirs("results", exist_ok=True)
    grid_rows, final_rows = [], []

    for name, (X, y) in make_datasets():
        num_classes = len(set(y))
        for seed in SEEDS:
            (X_tr, X_va, X_te, y_tr, y_va, y_te,
             Y_tr, Y_va, Y_te) = get_splits(X, y, seed=seed)

            best = None  # (val_acc, experts, hidden, lam)
            for experts, hidden, lam in itertools.product(EXPERTS_GRID, HIDDEN_GRID, LAM_GRID):
                model = FBERNetwork([X.shape[1], hidden], num_classes,
                                    num_experts=experts, lam=lam, seed=seed)
                t0 = time.perf_counter()
                model.fit(X_tr, Y_tr)
                fit_time = time.perf_counter() - t0
                val_acc = accuracy_score(y_va, model.predict(X_va))
                test_acc = accuracy_score(y_te, model.predict(X_te))
                grid_rows.append({"Dataset": name, "Seed": seed, "Experts": experts,
                                  "Hidden": hidden, "Lambda": lam,
                                  "Val Acc": val_acc, "Test Acc": test_acc,
                                  "Fit Time (s)": fit_time})
                if best is None or val_acc > best[0]:
                    best = (val_acc, experts, hidden, lam)

            X_full = np.vstack((X_tr, X_va))
            Y_full = np.vstack((Y_tr, Y_va))
            y_full = np.concatenate((y_tr, y_va))

            def retrain(experts, hidden, lam):
                m = FBERNetwork([X.shape[1], hidden], num_classes,
                                num_experts=experts, lam=lam, seed=seed)
                t0 = time.perf_counter()
                m.fit(X_full, Y_full)
                return accuracy_score(y_te, m.predict(X_te)), time.perf_counter() - t0

            _, b_exp, b_hid, b_lam = best
            acc, t = retrain(b_exp, b_hid, b_lam)
            final_rows.append({"Dataset": name, "Seed": seed, "Method": "FBER (best by val)",
                               "Test Acc": acc, "Fit Time (s)": t,
                               "Config": f"K={b_exp},h={b_hid},lam={b_lam}"})

            # K=1 ablation: best config restricted to K=1, selected on val
            sub = [r for r in grid_rows if r["Dataset"] == name and r["Seed"] == seed
                   and r["Experts"] == 1]
            r1 = max(sub, key=lambda r: r["Val Acc"])
            acc1, t1 = retrain(1, r1["Hidden"], r1["Lambda"])
            final_rows.append({"Dataset": name, "Seed": seed, "Method": "FBER K=1 (no routing)",
                               "Test Acc": acc1, "Fit Time (s)": t1,
                               "Config": f"K=1,h={r1['Hidden']},lam={r1['Lambda']}"})

            for bname, clf in baselines(seed).items():
                t0 = time.perf_counter()
                clf.fit(X_full, y_full)
                bt = time.perf_counter() - t0
                final_rows.append({"Dataset": name, "Seed": seed, "Method": bname,
                                   "Test Acc": accuracy_score(y_te, clf.predict(X_te)),
                                   "Fit Time (s)": bt, "Config": "default"})
        print(f"finished {name}")

    df_grid = pd.DataFrame(grid_rows)
    df_final = pd.DataFrame(final_rows)
    df_grid.to_csv("results/fber_full_grid_results.csv", index=False)
    df_final.to_csv("results/fber_final_runs.csv", index=False)

    summary = (df_final.groupby(["Dataset", "Method"])["Test Acc"]
               .agg(["mean", "std"]).round(4).reset_index())
    summary.to_csv("results/fber_summary.csv", index=False)

    print("\n=== TEST ACCURACY, mean +- std over", len(SEEDS), "seeds ===")
    for name in summary["Dataset"].unique():
        print(f"\n{name}")
        part = summary[summary["Dataset"] == name]
        for _, r in part.iterrows():
            print(f"  {r['Method']:<24} {r['mean']:.4f} +- {r['std']:.4f}")
    print("\nSaved: results/fber_full_grid_results.csv, fber_final_runs.csv, fber_summary.csv")


if __name__ == "__main__":
    run()
