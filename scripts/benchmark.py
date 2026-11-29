import sys
import os
import time
import itertools
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits, make_moons, make_circles
from sklearn.metrics import accuracy_score
from fber.network import FBERNetwork
from fber.utils import get_splits

def run_exhaustive_benchmark():
    datasets = [
        ("Iris", load_iris(return_X_y=True)),
        ("Wine", load_wine(return_X_y=True)),
        ("Breast Cancer", load_breast_cancer(return_X_y=True)),
        ("Digits", load_digits(return_X_y=True)),
        ("Make Moons", make_moons(n_samples=1000, noise=0.1, random_state=42)),
        ("Make Circles", make_circles(n_samples=1000, noise=0.05, factor=0.5, random_state=42))
    ]
    
    all_results = []
    best_models_summary = []

    print("Running Exhaustive Grid Search. This will generate a CSV for your report...\n")

    for name, (X, y) in datasets:
        num_classes = len(set(y))
        X_train, X_val, X_test, y_train, y_val, y_test, Y_train, Y_val, Y_test = get_splits(X, y)
        
        # Define the search space
        experts_grid = [2, 3, 5, 8]
        experts_grid = [e for e in experts_grid if e <= num_classes]
        if num_classes > 2 and num_classes not in experts_grid:
            experts_grid.append(num_classes)
            
        hidden_grid = [32, 64, 128]
        lam_grid = [1e-3, 1e-2, 1e-1]
        
        best_val_acc = 0
        best_params = None
        
        # 1. Evaluate every possible combination
        for experts, hidden, lam in itertools.product(experts_grid, hidden_grid, lam_grid):
            model = FBERNetwork([X.shape[1], hidden], num_classes, num_experts=experts, lam=lam)
            
            t0 = time.time()
            model.fit(X_train, Y_train)
            train_time = time.time() - t0
            
            # Measure accuracy on Validation set (used for selection)
            val_preds = model.predict(X_val)
            val_acc = accuracy_score(y_val, val_preds)
            
            # Measure accuracy on Test set (recorded for reporting, but not selection)
            test_preds = model.predict(X_test)
            test_acc = accuracy_score(y_test, test_preds)
            
            # Record this specific run
            all_results.append({
                "Dataset": name,
                "Experts": experts,
                "Hidden Size": hidden,
                "Lambda": lam,
                "Val Accuracy": round(val_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Train Time (s)": round(train_time, 5)
            })
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (experts, hidden, lam, val_acc, test_acc, train_time)
                
        # 2. Retrain the best found model on Train + Val
        best_experts, best_hidden, best_lam, best_val, best_test_during_grid, _ = best_params
        
        X_full = np.vstack((X_train, X_val))
        Y_full = np.vstack((Y_train, Y_val))
        y_full = np.concatenate((y_train, y_val))
        
        final_model = FBERNetwork([X.shape[1], best_hidden], num_classes, num_experts=best_experts, lam=best_lam)
        
        t0 = time.time()
        final_model.fit(X_full, Y_full)
        final_train_time = time.time() - t0
        
        final_test_preds = final_model.predict(X_test)
        final_test_acc = accuracy_score(y_test, final_test_preds)
        
        best_models_summary.append({
            "Dataset": name,
            "Best Experts": best_experts,
            "Best Hidden": best_hidden,
            "Best Lambda": best_lam,
            "Val Accuracy": round(best_val, 4),
            "Final Test Accuracy (Retrained)": round(final_test_acc, 4),
            "Total Grid Time (s)": round(final_train_time * len(experts_grid) * len(hidden_grid) * len(lam_grid), 4)
        })

    # 3. Save to CSV for your report
    df_full = pd.DataFrame(all_results)
    df_full.to_csv("fber_full_grid_results.csv", index=False)
    
    df_best = pd.DataFrame(best_models_summary)
    df_best.to_csv("fber_best_models_summary.csv", index=False)

    # 4. Print Summary to Console
    print("=== BEST MODEL PER DATASET (Retrained on Train+Val) ===")
    print(df_best.to_string(index=False))
    print("\nAll 108+ individual runs have been saved to 'fber_full_grid_results.csv'")
    print("The best summary has been saved to 'fber_best_models_summary.csv'")

if __name__ == "__main__":
    run_exhaustive_benchmark()