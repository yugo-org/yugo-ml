"""
Model 2: Journey Ranker Training Script
========================================
Trains a LightGBM pairwise classifier to rank journeys
based on real user preference signals from Phase 4 user study.

Usage:
    python training/train_ranker.py

Input:
    data/preference_logs.csv

Output:
    models/ranker_model.txt
    models/ranker_features.pkl
    plots/ranker_feature_importance.png
    plots/ranker_vs_cost_function.png
    plots/ranker_preference_patterns.png
    plots/ranker_confusion.png
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import json
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    classification_report
)

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings


# ── Plotting style ───────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d2e',
    'axes.edgecolor':   '#3d4166',
    'axes.labelcolor':  '#e0e0e0',
    'text.color':       '#e0e0e0',
    'xtick.color':      '#a0a0b0',
    'ytick.color':      '#a0a0b0',
    'grid.color':       '#2a2d3e',
    'grid.alpha':       0.5,
    'figure.dpi':       120,
})

ACCENT  = '#6c63ff'
ACCENT2 = '#ff6584'
ACCENT3 = '#43e97b'
WARN    = '#ffa500'

PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(exist_ok=True)

# Feature names matching JourneyFeatures in Spring Boot
JOURNEY_FEATURES = [
    'total_time_sec',
    'num_transfers',
    'total_walk_meters',
    'total_fare_npr',
    'confidence_tier',
    'departure_wait_sec',
    'num_legs',
]

PAIR_FEATURES = [f'diff_{f}' for f in JOURNEY_FEATURES]


# ── Step 1: Load and parse ────────────────────────────────────────

def load_preference_logs() -> pd.DataFrame:
    path = settings.data_path / 'preference_logs.csv'
    if not path.exists():
        print(f"ERROR: {path} not found.")
        print("Run: python training/generate_sample_data.py")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} preference log sessions")
    return df


def parse_journey(j: dict) -> dict:
    """Extract numeric features from a journey dict."""
    return {
        'total_time_sec':     j.get('totalTimeSeconds', 0),
        'num_transfers':      j.get('numTransfers', 0),
        'total_walk_meters':  j.get('totalWalkMeters', 0.0),
        'total_fare_npr':     j.get('totalFareNpr', 0),
        'confidence_tier':    j.get('confidenceTier', 3),
        'departure_wait_sec': j.get('departureWaitSeconds', 0),
        'num_legs':           j.get('numLegs', 1),
    }


def build_pairwise_dataset(df_logs: pd.DataFrame):
    """
    Convert preference logs into pairwise comparison rows.

    For each session with n journeys:
      - chosen vs rejected_1 → positive sample (label=1)
      - chosen vs rejected_2 → positive sample (label=1)
      - rejected_1 vs chosen → negative sample (label=0)
      etc.
    """
    rows = []
    skipped = 0
    raw_journeys = []  # For pattern analysis plots

    for _, log in df_logs.iterrows():
        try:
            journeys    = json.loads(log['journeys_json'])
            chosen_idx  = int(log['chosen_index'])

            if chosen_idx >= len(journeys) or len(journeys) < 2:
                skipped += 1
                continue

            chosen = parse_journey(journeys[chosen_idx])

            for i, j in enumerate(journeys):
                if i == chosen_idx:
                    continue
                rejected = parse_journey(j)

                # Positive: chosen - rejected
                pos = {f'diff_{k}': chosen[k] - rejected[k]
                       for k in chosen}
                pos['label'] = 1
                rows.append(pos)

                # Negative: rejected - chosen
                neg = {f'diff_{k}': rejected[k] - chosen[k]
                       for k in chosen}
                neg['label'] = 0
                rows.append(neg)

            # For analysis
            for i, j in enumerate(journeys):
                raw_journeys.append({
                    **parse_journey(j),
                    'was_chosen': int(i == chosen_idx),
                    'session_id': log['session_id']
                })

        except Exception as e:
            skipped += 1
            continue

    print(f"Built {len(rows)} pairwise samples from {len(df_logs) - skipped} valid sessions")
    print(f"Skipped {skipped} invalid/incomplete sessions")

    df_pairs = pd.DataFrame(rows)
    df_raw   = pd.DataFrame(raw_journeys)
    return df_pairs, df_raw


# ── Step 2: Train ─────────────────────────────────────────────────

def train_ranker(X_train, y_train, X_test, y_test):
    model = lgb.LGBMClassifier(
        objective='binary',
        n_estimators=150,
        learning_rate=0.04,
        max_depth=4,
        num_leaves=15,
        min_child_samples=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    callbacks = [
        lgb.early_stopping(stopping_rounds=25, verbose=True),
        lgb.log_evaluation(period=25),
    ]

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=callbacks,
    )

    return model


# ── Step 3: Evaluate ─────────────────────────────────────────────

def cost_function_score(journey: dict,
                         alpha=1.0, beta=180.0, gamma=1.5) -> float:
    """Lower is better. Hardcoded weights from current system."""
    return (
        alpha * journey['total_time_sec']
        + beta  * journey['num_transfers']
        + gamma * (journey['total_walk_meters'] / 1.2)
    )


def evaluate_against_cost_function(model, df_logs: pd.DataFrame) -> dict:
    """
    Compare ML ranker accuracy vs hardcoded cost function.
    This is your main evaluation metric for the report.
    """
    ml_correct   = 0
    cost_correct = 0
    total        = 0

    session_results = []

    for _, log in df_logs.iterrows():
        try:
            journeys   = json.loads(log['journeys_json'])
            chosen_idx = int(log['chosen_index'])

            if chosen_idx >= len(journeys) or len(journeys) < 2:
                continue

            chosen_j = parse_journey(journeys[chosen_idx])

            for i, j in enumerate(journeys):
                if i == chosen_idx:
                    continue

                other_j = parse_journey(j)

                # Cost function comparison
                chosen_cost = cost_function_score(chosen_j)
                other_cost  = cost_function_score(other_j)
                cost_wins   = int(chosen_cost < other_cost)

                # ML comparison
                diff = {f'diff_{k}': chosen_j[k] - other_j[k]
                        for k in chosen_j}
                diff_df  = pd.DataFrame([diff])[PAIR_FEATURES]
                ml_prob  = model.predict_proba(diff_df)[0][1]
                ml_wins  = int(ml_prob > 0.5)

                ml_correct   += ml_wins
                cost_correct += cost_wins
                total        += 1

                session_results.append({
                    'ml_correct':   ml_wins,
                    'cost_correct': cost_wins,
                    'ml_prob':      ml_prob,
                    'time_diff':    chosen_j['total_time_sec'] - other_j['total_time_sec'],
                    'transfer_diff': chosen_j['num_transfers'] - other_j['num_transfers'],
                })

        except:
            continue

    print("\n" + "=" * 50)
    print("JOURNEY RANKER — EVALUATION RESULTS")
    print("=" * 50)
    print(f"Total journey comparisons: {total}")
    print(f"Cost function accuracy:    {cost_correct/total:.1%}")
    print(f"ML ranker accuracy:        {ml_correct/total:.1%}")
    print(f"Improvement:               +{(ml_correct-cost_correct)/total:.1%}")
    print("-" * 50)
    print(f"Baseline (random):         50.0%")
    print(f"Cost function:             {cost_correct/total:.1%}")
    print(f"ML ranker:                 {ml_correct/total:.1%}")
    print("=" * 50)

    return {
        'ml_accuracy':   ml_correct / total,
        'cost_accuracy': cost_correct / total,
        'total':         total,
        'session_results': pd.DataFrame(session_results),
    }


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred_label = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred_label)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"\nPairwise binary accuracy: {acc:.3f}")
    print(f"ROC-AUC:                  {auc:.3f}")
    print(f"\nClassification report:")
    print(classification_report(y_test, y_pred_label,
                                 target_names=['Rejected','Chosen']))

    return {
        'accuracy':       acc,
        'auc':            auc,
        'y_pred_proba':   y_pred_proba,
        'y_pred_label':   y_pred_label,
    }


# ── Step 4: Visualisations ────────────────────────────────────────

def plot_feature_importance(model):
    importance = pd.DataFrame({
        'feature':    [f.replace('diff_', '').replace('_', ' ')
                       for f in PAIR_FEATURES],
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [ACCENT if v == importance['importance'].max()
              else ('#ff6584' if v > importance['importance'].median()
              else '#3d4166')
              for v in importance['importance']]

    ax.barh(importance['feature'], importance['importance'],
            color=colors, edgecolor='none', height=0.65)

    ax.set_xlabel('Feature Importance (LightGBM gain)')
    ax.set_title(
        'Journey Ranker — What Kathmandu Commuters Actually Care About\n'
        'Learned from real user preference data',
        pad=15
    )
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top', 'right', 'left']].set_visible(False)

    # Annotate all values
    for _, row in importance.iterrows():
        ax.annotate(
            f"  {row['importance']:.0f}",
            xy=(row['importance'], row['feature']),
            va='center', color='#a0a0b0', fontsize=9
        )

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'ranker_feature_importance.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'ranker_feature_importance.png'}")


def plot_vs_cost_function(eval_results: dict):
    session_df = eval_results['session_results']

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # Plot 1: Bar comparison
    ax1 = fig.add_subplot(gs[0])
    methods  = ['Random\nBaseline', 'Cost\nFunction', 'ML\nRanker']
    accs     = [0.50, eval_results['cost_accuracy'], eval_results['ml_accuracy']]
    bar_cols = ['#3d4166', ACCENT2, ACCENT]

    bars = ax1.bar(methods, [a * 100 for a in accs],
                   color=bar_cols, edgecolor='none', width=0.5)
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Ranking Accuracy\nUser Study Comparison')
    ax1.set_ylim(0, 100)
    ax1.axhline(50, color='white', linestyle='--', alpha=0.3)
    ax1.grid(axis='y', alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    for bar, acc in zip(bars, accs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f'{acc:.1%}', ha='center', va='bottom',
            fontsize=11, fontweight='bold'
        )

    # Plot 2: Where ML beats cost function (transfer cases)
    ax2 = fig.add_subplot(gs[1])
    both_wrong   = ((session_df['ml_correct'] == 0) &
                    (session_df['cost_correct'] == 0)).sum()
    both_right   = ((session_df['ml_correct'] == 1) &
                    (session_df['cost_correct'] == 1)).sum()
    only_ml      = ((session_df['ml_correct'] == 1) &
                    (session_df['cost_correct'] == 0)).sum()
    only_cost    = ((session_df['ml_correct'] == 0) &
                    (session_df['cost_correct'] == 1)).sum()

    labels = ['Both correct', 'Only ML correct',
              'Only cost fn correct', 'Both wrong']
    values = [both_right, only_ml, only_cost, both_wrong]
    clrs   = [ACCENT3, ACCENT, WARN, ACCENT2]
    wedges, texts, autotexts = ax2.pie(
        values, labels=None, colors=clrs,
        autopct='%1.0f%%', startangle=90,
        wedgeprops={'edgecolor': '#0f1117', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(9)
    ax2.set_title('Disagreement Analysis\nML vs Cost Function')
    ax2.legend(labels, loc='lower center', bbox_to_anchor=(0.5, -0.15),
               fontsize=8, ncol=2)

    # Plot 3: ML confidence on correct vs incorrect
    ax3 = fig.add_subplot(gs[2])
    correct_probs   = session_df[session_df['ml_correct'] == 1]['ml_prob']
    incorrect_probs = session_df[session_df['ml_correct'] == 0]['ml_prob']

    ax3.hist(correct_probs,   bins=20, alpha=0.7, color=ACCENT3,
             label=f'Correct (n={len(correct_probs)})',
             edgecolor='none', density=True)
    ax3.hist(incorrect_probs, bins=20, alpha=0.7, color=ACCENT2,
             label=f'Incorrect (n={len(incorrect_probs)})',
             edgecolor='none', density=True)
    ax3.axvline(0.5, color='white', linestyle='--', alpha=0.5)
    ax3.set_xlabel('ML Preference Probability')
    ax3.set_ylabel('Density')
    ax3.set_title('ML Confidence Distribution')
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.spines[['top', 'right']].set_visible(False)

    fig.suptitle('ML Ranker vs Cost Function — User Study Evaluation',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.savefig(PLOTS_DIR / 'ranker_vs_cost_function.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'ranker_vs_cost_function.png'}")


def plot_preference_patterns(df_raw: pd.DataFrame):
    """
    What do users actually choose? Shows empirical preference patterns.
    This is the academic contribution — measuring Kathmandu commuter preferences.
    """
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)

    # Plot 1: Transfer distribution in chosen vs rejected
    ax1 = fig.add_subplot(gs[0])
    chosen   = df_raw[df_raw['was_chosen'] == 1]
    rejected = df_raw[df_raw['was_chosen'] == 0]

    transfer_counts = range(0, df_raw['num_transfers'].max() + 1)
    chosen_dist   = [chosen['num_transfers'].eq(t).mean()
                     for t in transfer_counts]
    rejected_dist = [rejected['num_transfers'].eq(t).mean()
                     for t in transfer_counts]

    x = np.arange(len(transfer_counts))
    ax1.bar(x - 0.2, chosen_dist,   0.4, label='Chosen',   color=ACCENT,  alpha=0.85)
    ax1.bar(x + 0.2, rejected_dist, 0.4, label='Rejected', color=ACCENT2, alpha=0.85)
    ax1.set_xlabel('Number of Transfers')
    ax1.set_ylabel('Proportion')
    ax1.set_title('Transfer Preference\nChosen vs Rejected')
    ax1.set_xticks(x)
    ax1.set_xticklabels(transfer_counts)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    # Plot 2: Walk distance preference
    ax2 = fig.add_subplot(gs[1])
    bins = [0, 1, 150, 300, 600, 9999]
    labels_walk = ['0m', '1-150m', '150-300m', '300-600m', '>600m']
    chosen['walk_bin']   = pd.cut(chosen['total_walk_meters'],
                                   bins=bins, labels=labels_walk)
    rejected['walk_bin'] = pd.cut(rejected['total_walk_meters'],
                                   bins=bins, labels=labels_walk)

    chosen_walk   = chosen['walk_bin'].value_counts(normalize=True).sort_index()
    rejected_walk = rejected['walk_bin'].value_counts(normalize=True).sort_index()

    xw = np.arange(len(labels_walk))
    ax2.bar(xw - 0.2, [chosen_walk.get(l, 0) for l in labels_walk],
            0.4, label='Chosen', color=ACCENT, alpha=0.85)
    ax2.bar(xw + 0.2, [rejected_walk.get(l, 0) for l in labels_walk],
            0.4, label='Rejected', color=ACCENT2, alpha=0.85)
    ax2.set_xlabel('Walking Distance')
    ax2.set_ylabel('Proportion')
    ax2.set_title('Walking Preference\nChosen vs Rejected')
    ax2.set_xticks(xw)
    ax2.set_xticklabels(labels_walk, rotation=20, ha='right')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)
    ax2.spines[['top', 'right']].set_visible(False)

    # Plot 3: Travel time distribution
    ax3 = fig.add_subplot(gs[2])
    ax3.hist(chosen['total_time_sec'] / 60,   bins=20, alpha=0.7,
             color=ACCENT,  label='Chosen',   edgecolor='none', density=True)
    ax3.hist(rejected['total_time_sec'] / 60, bins=20, alpha=0.7,
             color=ACCENT2, label='Rejected', edgecolor='none', density=True)
    ax3.axvline(chosen['total_time_sec'].median() / 60,
                color=ACCENT,  linestyle='--', alpha=0.8)
    ax3.axvline(rejected['total_time_sec'].median() / 60,
                color=ACCENT2, linestyle='--', alpha=0.8)
    ax3.set_xlabel('Travel Time (minutes)')
    ax3.set_ylabel('Density')
    ax3.set_title('Travel Time Preference\nChosen vs Rejected')
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)
    ax3.spines[['top', 'right']].set_visible(False)

    fig.suptitle(
        'Kathmandu Commuter Preference Patterns — Empirical Analysis\n'
        'Learned from Phase 4 User Study',
        fontsize=12, fontweight='bold', y=1.02
    )
    plt.savefig(PLOTS_DIR / 'ranker_preference_patterns.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'ranker_preference_patterns.png'}")


def plot_roc_and_confusion(y_test, eval_result: dict):
    from sklearn.metrics import roc_curve

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, eval_result['y_pred_proba'])
    ax1.plot(fpr, tpr, color=ACCENT, linewidth=2,
             label=f"AUC = {eval_result['auc']:.3f}")
    ax1.plot([0, 1], [0, 1], '--', color='white', alpha=0.3,
             label='Random (AUC = 0.5)')
    ax1.fill_between(fpr, tpr, alpha=0.1, color=ACCENT)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve — Journey Ranker')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    # Confusion matrix
    cm = confusion_matrix(y_test, eval_result['y_pred_label'])
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Purples',
        xticklabels=['Predicted Rejected', 'Predicted Chosen'],
        yticklabels=['Actually Rejected', 'Actually Chosen'],
        ax=ax2, cbar=False,
        linewidths=0.5, linecolor='#0f1117'
    )
    ax2.set_title('Confusion Matrix — Pairwise Ranking')

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'ranker_roc_confusion.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'ranker_roc_confusion.png'}")


# ── Step 5: Save ──────────────────────────────────────────────────

def save_ranker(model):
    settings.models_path.mkdir(exist_ok=True)

    model.booster_.save_model(str(settings.models_path / 'ranker_model.txt'))

    with open(settings.models_path / 'ranker_features.pkl', 'wb') as f:
        pickle.dump(PAIR_FEATURES, f)

    meta = {
        'model_type':       'lightgbm_binary_classifier',
        'objective':        'pairwise_ranking',
        'journey_features': JOURNEY_FEATURES,
        'pair_features':    PAIR_FEATURES,
        'n_estimators':     model.n_estimators_,
    }
    with open(settings.models_path / 'ranker_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved: {settings.models_path / 'ranker_model.txt'}")
    print(f"Saved: {settings.models_path / 'ranker_features.pkl'}")
    print(f"Saved: {settings.models_path / 'ranker_meta.json'}")


# ── Main ──────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 50)
    print("YUGO — JOURNEY RANKER TRAINING")
    print("=" * 50)

    # 1. Load
    df_logs = load_preference_logs()

    if len(df_logs) < settings.ranker_min_samples:
        print(f"\nWARNING: Only {len(df_logs)} sessions.")
        print(f"Recommend at least {settings.ranker_min_samples} for reliable training.")

    # 2. Build pairwise dataset
    df_pairs, df_raw = build_pairwise_dataset(df_logs)

    if len(df_pairs) < 30:
        print("ERROR: Not enough pairwise samples to train.")
        print("Collect more user preference data from the user study.")
        sys.exit(1)

    print(f"\nLabel distribution:\n{df_pairs['label'].value_counts()}")

    # 3. Split
    X = df_pairs[PAIR_FEATURES]
    y = df_pairs['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    # 4. Train
    print("\nTraining LightGBM ranker...")
    model = train_ranker(X_train, y_train, X_test, y_test)

    # 5. Evaluate binary metrics
    eval_result = evaluate_model(model, X_test, y_test)

    # 6. Compare against cost function (main result)
    comparison = evaluate_against_cost_function(model, df_logs)

    # 7. Visualise
    print("\nGenerating plots...")
    plot_feature_importance(model)
    plot_vs_cost_function(comparison)
    plot_preference_patterns(df_raw)
    plot_roc_and_confusion(y_test, eval_result)

    # 8. Save
    save_ranker(model)

    print(f"\n✓ Ranker training complete.")
    print(f"  ML accuracy:   {comparison['ml_accuracy']:.1%}")
    print(f"  Cost function: {comparison['cost_accuracy']:.1%}")
    print(f"  Improvement:   +{(comparison['ml_accuracy'] - comparison['cost_accuracy']):.1%}")
    print(f"  Plots saved to: {PLOTS_DIR}/")


if __name__ == '__main__':
    main()