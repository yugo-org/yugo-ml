"""
Evaluation Script
==================
Loads trained models and generates final evaluation report.
Run this after both train_eta.py and train_ranker.py complete.

Usage:
    python training/evaluate.py

Output:
    Console: full evaluation report with all metric numbers
    plots/evaluation_summary.png  — summary figure for report
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pickle
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings

plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d2e',
    'axes.edgecolor':   '#3d4166',
    'axes.labelcolor':  '#e0e0e0',
    'text.color':       '#e0e0e0',
    'xtick.color':      '#a0a0b0',
    'ytick.color':      '#a0a0b0',
    'grid.color':       '#2a2d3e',
    'figure.dpi':       120,
})

ACCENT  = '#6c63ff'
ACCENT2 = '#ff6584'
ACCENT3 = '#43e97b'
WARN    = '#ffa500'
PLOTS_DIR = Path('plots')


def load_models():
    models = {}

    try:
        eta = xgb.XGBRegressor()
        eta.load_model(str(settings.models_path / 'eta_model.json'))
        with open(settings.models_path / 'eta_mappings.pkl', 'rb') as f:
            mappings = pickle.load(f)
        models['eta'] = eta
        models['eta_mappings'] = mappings
        print("✓ ETA model loaded")
    except Exception as e:
        print(f"✗ ETA model not found: {e}")

    try:
        ranker = lgb.Booster(model_file=str(settings.models_path / 'ranker_model.txt'))
        with open(settings.models_path / 'ranker_features.pkl', 'rb') as f:
            ranker_features = pickle.load(f)
        models['ranker'] = ranker
        models['ranker_features'] = ranker_features
        print("✓ Ranker model loaded")
    except Exception as e:
        print(f"✗ Ranker model not found: {e}")

    return models


def evaluate_eta_tiers(models: dict) -> dict:
    """
    Compare all ETA tiers on test data.
    Produces the tier comparison table for your report.
    """
    from sklearn.metrics import mean_absolute_error

    path = settings.data_path / 'segment_observations.csv'
    if not path.exists():
        print("No segment data for ETA evaluation")
        return {}

    df = pd.read_csv(path)
    df = df.dropna(subset=['actual_seconds'])
    df = df[(df['actual_seconds'] >= 30) & (df['actual_seconds'] <= 7200)]

    # Use last 20% as test set (simulate field trial holdout)
    n_test = int(len(df) * 0.2)
    df_test = df.tail(n_test).copy()

    results = {}

    # DEFAULT tier: distance / 15 km/h
    default_pred = df_test['distance_km'] / 15.0 * 3600
    results['DEFAULT'] = mean_absolute_error(
        df_test['actual_seconds'], default_pred
    )

    # HISTORICAL tier: group avg by hour + day
    hist_avg = df.groupby(
        ['route_id', 'from_stop_id', 'to_stop_id', 'hour_of_day', 'day_of_week']
    )['actual_seconds'].mean()

    hist_preds = []
    for _, row in df_test.iterrows():
        key = (row['route_id'], row['from_stop_id'], row['to_stop_id'],
               row['hour_of_day'], row['day_of_week'])
        hist_preds.append(hist_avg.get(key, df['actual_seconds'].mean()))

    results['HISTORICAL'] = mean_absolute_error(
        df_test['actual_seconds'], hist_preds
    )

    # ML tier
    if 'eta' in models:
        from training.train_eta import engineer_features, FEATURES
        df_full = engineer_features(pd.concat([df, df_test]).drop_duplicates())
        df_test_eng = df_full.tail(n_test)
        X_test = df_test_eng[FEATURES]
        y_test = df_test_eng['actual_seconds']

        ml_pred = models['eta'].predict(X_test)
        results['ML'] = mean_absolute_error(y_test, ml_pred)

    return results


def print_final_report(eta_results: dict, ranker_accuracy: dict):
    print("\n")
    print("╔" + "═" * 56 + "╗")
    print("║" + "  YUGO ML SERVICE — FINAL EVALUATION REPORT".center(56) + "║")
    print("╠" + "═" * 56 + "╣")

    print("║" + "  MODEL 1: ETA PREDICTOR".ljust(56) + "║")
    print("╠" + "─" * 56 + "╣")

    tiers = ['DEFAULT', 'HISTORICAL', 'ML']
    targets = {'DEFAULT': None, 'HISTORICAL': 180, 'ML': 90}
    for tier in tiers:
        if tier in eta_results:
            mae = eta_results[tier]
            target = targets[tier]
            status = ''
            if target:
                status = '✓' if mae <= target else '✗'
            print(f"║  {tier:<12} MAE: {mae:>6.1f}s  "
                  f"({mae/60:.1f} min)  {status}".ljust(57) + "║")

    if 'ML' in eta_results and 'HISTORICAL' in eta_results:
        improvement = eta_results['HISTORICAL'] - eta_results['ML']
        pct = improvement / eta_results['HISTORICAL'] * 100
        print("╠" + "─" * 56 + "╣")
        print(f"║  Improvement over HISTORICAL: "
              f"{improvement:.1f}s ({pct:.1f}%)".ljust(56) + "║")

    print("╠" + "═" * 56 + "╣")
    print("║" + "  MODEL 2: JOURNEY RANKER".ljust(56) + "║")
    print("╠" + "─" * 56 + "╣")

    if ranker_accuracy:
        print(f"║  Random baseline:    50.0%".ljust(57) + "║")
        print(f"║  Cost function:      "
              f"{ranker_accuracy.get('cost', 0):.1%}".ljust(57) + "║")
        print(f"║  ML ranker:          "
              f"{ranker_accuracy.get('ml', 0):.1%}".ljust(57) + "║")

        improvement = ranker_accuracy.get('ml', 0) - ranker_accuracy.get('cost', 0)
        print("╠" + "─" * 56 + "╣")
        print(f"║  Improvement over cost function: "
              f"+{improvement:.1%}".ljust(56) + "║")

    print("╚" + "═" * 56 + "╝")


def plot_summary(eta_results: dict, ranker_accuracy: dict):
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # ETA tier comparison
    ax1 = fig.add_subplot(gs[0])
    tiers = [t for t in ['DEFAULT', 'HISTORICAL', 'ML'] if t in eta_results]
    maes  = [eta_results[t] for t in tiers]
    clrs  = [ACCENT2 if t != 'ML' else ACCENT for t in tiers]

    bars = ax1.bar(tiers, maes, color=clrs, edgecolor='none', width=0.5)

    # Target lines
    ax1.axhline(90,  color=ACCENT3, linestyle='--', linewidth=1.5,
                label='ML target (90s)', alpha=0.8)
    ax1.axhline(180, color=WARN,    linestyle='--', linewidth=1.5,
                label='HIST target (180s)', alpha=0.8)

    for bar, mae in zip(bars, maes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f'{mae:.0f}s', ha='center', va='bottom',
            fontsize=11, fontweight='bold'
        )

    ax1.set_ylabel('Mean Absolute Error (seconds)')
    ax1.set_title('ETA Prediction — Tier Comparison\nML vs Baselines')
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    # Ranker comparison
    ax2 = fig.add_subplot(gs[1])
    methods = ['Random\nBaseline', 'Cost\nFunction', 'ML\nRanker']
    accs    = [
        0.50,
        ranker_accuracy.get('cost', 0),
        ranker_accuracy.get('ml', 0)
    ]
    bar_cols = ['#3d4166', ACCENT2, ACCENT]

    bars2 = ax2.bar(methods, [a * 100 for a in accs],
                    color=bar_cols, edgecolor='none', width=0.5)
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(0, 100)
    ax2.set_title('Journey Ranking — Accuracy Comparison\nML vs Cost Function')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.3)
    ax2.grid(axis='y', alpha=0.3)
    ax2.spines[['top', 'right']].set_visible(False)

    for bar, acc in zip(bars2, accs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f'{acc:.1%}', ha='center', va='bottom',
            fontsize=11, fontweight='bold'
        )

    fig.suptitle('Yugo ML Service — Final Evaluation Summary',
                 fontsize=13, fontweight='bold')
    plt.savefig(PLOTS_DIR / 'evaluation_summary.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"\nSaved: {PLOTS_DIR / 'evaluation_summary.png'}")


def main():
    print("\n" + "=" * 50)
    print("YUGO — FULL ML EVALUATION")
    print("=" * 50)

    PLOTS_DIR.mkdir(exist_ok=True)

    models = load_models()

    # ETA evaluation
    eta_results = {}
    try:
        eta_results = evaluate_eta_tiers(models)
    except Exception as e:
        print(f"ETA evaluation error: {e}")

    # Ranker evaluation (simplified — compare on preference logs)
    ranker_accuracy = {}
    if 'ranker' in models:
        try:
            import json as _json
            df_logs = pd.read_csv(settings.data_path / 'preference_logs.csv')

            ml_correct = cost_correct = total = 0
            for _, log in df_logs.iterrows():
                try:
                    journeys   = _json.loads(log['journeys_json'])
                    chosen_idx = int(log['chosen_index'])
                    if chosen_idx >= len(journeys) or len(journeys) < 2:
                        continue

                    from training.train_ranker import parse_journey, cost_function_score
                    chosen_j = parse_journey(journeys[chosen_idx])

                    for i, j in enumerate(journeys):
                        if i == chosen_idx:
                            continue
                        other_j = parse_journey(j)

                        cost_correct += int(
                            cost_function_score(chosen_j) <
                            cost_function_score(other_j)
                        )

                        diff = {f'diff_{k}': chosen_j[k] - other_j[k]
                                for k in chosen_j}
                        diff_df = pd.DataFrame([diff])[models['ranker_features']]
                        ml_correct += int(
                            models['ranker'].predict(diff_df)[0] > 0.5
                        )
                        total += 1
                except:
                    continue

            ranker_accuracy = {
                'ml':   ml_correct / total if total > 0 else 0,
                'cost': cost_correct / total if total > 0 else 0,
            }
        except Exception as e:
            print(f"Ranker evaluation error: {e}")

    print_final_report(eta_results, ranker_accuracy)
    plot_summary(eta_results, ranker_accuracy)


if __name__ == '__main__':
    main()