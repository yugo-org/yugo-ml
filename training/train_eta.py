"""
Model 1: ETA Predictor Training Script
=======================================
Trains an XGBoost regression model to predict segment travel times.

Usage:
    python training/train_eta.py

Input:
    data/segment_observations.csv

Output:
    models/eta_model.json
    models/eta_mappings.pkl
    plots/eta_feature_importance.png
    plots/eta_prediction_quality.png
    plots/eta_hourly_mae.png
    plots/eta_error_distribution.png
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import json
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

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
    'font.family':      'DejaVu Sans',
})

ACCENT   = '#6c63ff'
ACCENT2  = '#ff6584'
ACCENT3  = '#43e97b'
WARN     = '#ffa500'

PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(exist_ok=True)


# ── Step 1: Load data ────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    path = settings.data_path / 'segment_observations.csv'
    if not path.exists():
        print(f"ERROR: {path} not found.")
        print("Run: python training/generate_sample_data.py (for dev)")
        print("Or export real data from DB first.")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nNull counts:\n{df.isnull().sum()}")
    return df


# ── Step 2: Feature engineering ─────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop rows with null targets
    before = len(df)
    df = df.dropna(subset=['actual_seconds'])
    print(f"Dropped {before - len(df)} rows with null actual_seconds")

    # Remove obvious outliers (< 30s or > 2 hours per segment)
    before = len(df)
    df = df[(df['actual_seconds'] >= 30) & (df['actual_seconds'] <= 7200)]
    print(f"Dropped {before - len(df)} outlier rows")

    # Fill missing GPS speed with segment median
    df['avg_speed_mps'] = df.groupby(
        ['route_id', 'from_stop_id', 'to_stop_id']
    )['avg_speed_mps'].transform(
        lambda x: x.fillna(x.median())
    )
    # Fill remaining nulls with global median
    df['avg_speed_mps'] = df['avg_speed_mps'].fillna(
        df['avg_speed_mps'].median()
    )

    # Peak hour flags
    s = settings
    df['is_peak_int']      = df['is_peak'].astype(int)
    df['is_morning_peak']  = (
        (df['hour_of_day'] >= s.peak_morning_start) &
        (df['hour_of_day'] <= s.peak_morning_end)
    ).astype(int)
    df['is_evening_peak']  = (
        (df['hour_of_day'] >= s.peak_evening_start) &
        (df['hour_of_day'] <= s.peak_evening_end)
    ).astype(int)
    df['is_weekend']       = (df['day_of_week'] >= 5).astype(int)
    df['is_weekday_peak']  = (
        df['is_peak_int'] & ~df['is_weekend'].astype(bool)
    ).astype(int)

    # Speed ratio: how much slower than expected?
    expected_speed_mps = (df['distance_km'] * 1000) / df['actual_seconds']
    df['speed_ratio'] = df['avg_speed_mps'] / (expected_speed_mps + 1e-6)
    df['speed_ratio'] = df['speed_ratio'].clip(0.1, 5.0)

    # Congestion index: inverse of speed normalised by distance
    df['congestion_index'] = (
        (1.0 / (df['avg_speed_mps'] + 1e-6)) * df['distance_km']
    )

    # Hour sin/cos encoding — captures cyclical nature of time
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    df['day_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # Encode UUIDs as category codes
    df['route_code'] = df['route_id'].astype('category').cat.codes
    df['from_code']  = df['from_stop_id'].astype('category').cat.codes
    df['to_code']    = df['to_stop_id'].astype('category').cat.codes

    return df


def build_mappings(df: pd.DataFrame) -> dict:
    """Save UUID → category code mappings for inference time."""
    return {
        'route_mapping': dict(enumerate(
            df['route_id'].astype('category').cat.categories
        )),
        'from_mapping': dict(enumerate(
            df['from_stop_id'].astype('category').cat.categories
        )),
        'to_mapping': dict(enumerate(
            df['to_stop_id'].astype('category').cat.categories
        )),
    }


FEATURES = [
    'route_code', 'from_code', 'to_code',
    'hour_of_day', 'day_of_week',
    'is_peak_int', 'is_morning_peak', 'is_evening_peak',
    'is_weekend', 'is_weekday_peak',
    'distance_km',
    # NOTE: avg_speed_mps / speed_ratio / congestion_index removed — they derive from
    # actual_seconds (the target), so they leak at train time and collapse to a constant
    # at inference (speed is unknown then). Dropping them makes the reported accuracy honest.
    'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
]

TARGET = 'actual_seconds'


# ── Step 3: Train model ──────────────────────────────────────────

def train_model(X_train, y_train, X_test, y_test):
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        gamma=0.1,
        random_state=42,
        eval_metric='mae',
        early_stopping_rounds=30,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=50,
    )

    return model


# ── Step 4: Evaluate ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, df_test_full) -> dict:
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Compute historical baseline MAE for comparison
    hist_avg = df_test_full.groupby(
        ['route_code', 'from_code', 'to_code', 'hour_of_day', 'day_of_week']
    )['actual_seconds'].transform('mean')
    global_avg = df_test_full['actual_seconds'].mean()
    hist_pred  = hist_avg.fillna(global_avg).reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)
    hist_mae   = mean_absolute_error(y_test_reset, hist_pred)

    # Default tier MAE (distance / 15km/h)
    default_pred = (df_test_full['distance_km'].reset_index(drop=True) / 15.0 * 3600)
    default_mae  = mean_absolute_error(y_test_reset, default_pred)

    print("\n" + "=" * 50)
    print("ETA PREDICTOR — EVALUATION RESULTS")
    print("=" * 50)
    print(f"ML Model MAE:         {mae:.1f} sec  ({mae/60:.1f} min)")
    print(f"ML Model RMSE:        {rmse:.1f} sec  ({rmse/60:.1f} min)")
    print(f"Historical tier MAE:  {hist_mae:.1f} sec  ({hist_mae/60:.1f} min)")
    print(f"Default tier MAE:     {default_mae:.1f} sec  ({default_mae/60:.1f} min)")
    print("-" * 50)
    if hist_mae > 0:
        print(f"Improvement vs HISTORICAL: {hist_mae - mae:.1f} sec "
              f"({(hist_mae - mae)/hist_mae*100:.1f}%)")
    else:
        print(f"Improvement vs HISTORICAL: {hist_mae - mae:.1f} sec")
    if default_mae > 0:
        print(f"Improvement vs DEFAULT:    {default_mae - mae:.1f} sec "
              f"({(default_mae - mae)/default_mae*100:.1f}%)")
    print("-" * 50)
    print(f"Target (ML tier):     ≤ 90 sec   → {'✓ PASS' if mae <= 90 else '✗ FAIL'}")
    print(f"Target (HIST tier):   ≤ 180 sec  → {'✓ PASS' if hist_mae <= 180 else '✗ FAIL'}")
    print("=" * 50)

    return {
        'ml_mae': mae,
        'ml_rmse': rmse,
        'hist_mae': hist_mae,
        'default_mae': default_mae,
        'y_pred': y_pred,
        'hist_pred': hist_pred.values[:len(y_test)],
    }


# ── Step 5: Visualisations ────────────────────────────────────────

def plot_feature_importance(model, features: list):
    importance = pd.DataFrame({
        'feature':   features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        importance['feature'],
        importance['importance'],
        color=[ACCENT if v > importance['importance'].median() else '#3d4166'
               for v in importance['importance']],
        edgecolor='none',
        height=0.7,
    )
    ax.set_xlabel('Feature Importance (XGBoost gain)')
    ax.set_title('ETA Predictor — Feature Importances\n'
                 'Which factors most affect Kathmandu segment travel time?',
                 pad=15)
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top', 'right', 'left']].set_visible(False)

    # Annotate top 3
    top3 = importance.nlargest(3, 'importance')
    for _, row in top3.iterrows():
        ax.annotate(
            f"  {row['importance']:.3f}",
            xy=(row['importance'], row['feature']),
            va='center', color=ACCENT, fontsize=9
        )

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'eta_feature_importance.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'eta_feature_importance.png'}")


def plot_prediction_quality(y_test, y_pred, hist_pred):
    fig = plt.figure(figsize=(16, 6))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # Plot 1: Actual vs Predicted scatter
    ax1 = fig.add_subplot(gs[0])
    ax1.scatter(y_test, y_pred, alpha=0.3, s=12,
                color=ACCENT, label='ML prediction', rasterized=True)
    ax1.scatter(y_test, hist_pred, alpha=0.2, s=8,
                color=ACCENT2, label='Historical avg', rasterized=True)
    lim = max(y_test.max(), y_pred.max())
    ax1.plot([0, lim], [0, lim], '--', color='white', alpha=0.4,
             linewidth=1, label='Perfect prediction')
    ax1.set_xlabel('Actual (seconds)')
    ax1.set_ylabel('Predicted (seconds)')
    ax1.set_title('Predicted vs Actual')
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    # Plot 2: Error distribution comparison
    ax2 = fig.add_subplot(gs[1])
    ml_errors   = y_pred - y_test.values
    hist_errors = hist_pred - y_test.values

    ax2.hist(ml_errors, bins=40, alpha=0.7, color=ACCENT,
             label=f'ML (MAE={np.abs(ml_errors).mean():.0f}s)',
             edgecolor='none', density=True)
    ax2.hist(hist_errors, bins=40, alpha=0.5, color=ACCENT2,
             label=f'Historical (MAE={np.abs(hist_errors).mean():.0f}s)',
             edgecolor='none', density=True)
    ax2.axvline(0, color='white', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Prediction Error (seconds)')
    ax2.set_ylabel('Density')
    ax2.set_title('Error Distribution')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.spines[['top', 'right']].set_visible(False)

    # Plot 3: Cumulative error (what % within N seconds)
    ax3 = fig.add_subplot(gs[2])
    thresholds = np.arange(0, 300, 5)
    ml_cdf   = [np.mean(np.abs(ml_errors)   <= t) for t in thresholds]
    hist_cdf = [np.mean(np.abs(hist_errors) <= t) for t in thresholds]

    ax3.plot(thresholds, ml_cdf,   color=ACCENT,  linewidth=2, label='ML')
    ax3.plot(thresholds, hist_cdf, color=ACCENT2, linewidth=2,
             linestyle='--', label='Historical')
    ax3.axvline(90,  color=ACCENT3, alpha=0.5, linestyle=':',
                label='90s target')
    ax3.axvline(180, color=WARN,    alpha=0.5, linestyle=':',
                label='180s target')
    ax3.set_xlabel('Error Threshold (seconds)')
    ax3.set_ylabel('% Predictions Within Threshold')
    ax3.set_title('Cumulative Error Distribution')
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.spines[['top', 'right']].set_visible(False)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    fig.suptitle('ETA Predictor — Prediction Quality', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.savefig(PLOTS_DIR / 'eta_prediction_quality.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'eta_prediction_quality.png'}")


def plot_hourly_mae(X_test, y_test, y_pred):
    df_eval = X_test.copy()
    df_eval['actual']    = y_test.values
    df_eval['predicted'] = y_pred
    df_eval['abs_error'] = np.abs(df_eval['actual'] - df_eval['predicted'])

    hourly = df_eval.groupby('hour_of_day')['abs_error'].agg(['mean', 'std', 'count'])

    fig, ax = plt.subplots(figsize=(13, 5))

    colors = []
    for h in hourly.index:
        if (7 <= h <= 10) or (17 <= h <= 20):
            colors.append(ACCENT2)   # Peak hours
        elif h < 6 or h >= 22:
            colors.append(ACCENT3)   # Night
        else:
            colors.append(ACCENT)    # Normal

    bars = ax.bar(hourly.index, hourly['mean'],
                  color=colors, alpha=0.85, edgecolor='none', width=0.7)

    # Error bars
    ax.errorbar(hourly.index, hourly['mean'],
                yerr=hourly['std'],
                fmt='none', color='white', alpha=0.4, capsize=3, linewidth=1)

    # Target lines
    ax.axhline(90,  color=ACCENT3, linestyle='--', linewidth=1.5,
               alpha=0.8, label='ML target (90s)')
    ax.axhline(180, color=WARN,    linestyle='--', linewidth=1.5,
               alpha=0.8, label='Historical target (180s)')

    # Sample count annotations
    for h, row in hourly.iterrows():
        ax.annotate(
            f"n={int(row['count'])}",
            xy=(h, row['mean'] + row['std'] + 5),
            ha='center', fontsize=7, color='#a0a0b0'
        )

    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ACCENT2, label='Peak hours (7–10, 17–20)'),
        Patch(facecolor=ACCENT,  label='Normal hours'),
        Patch(facecolor=ACCENT3, label='Night hours'),
    ]
    ax.legend(handles=legend_elements + [
        plt.Line2D([0], [0], color=ACCENT3, linestyle='--', label='ML target (90s)'),
        plt.Line2D([0], [0], color=WARN,    linestyle='--', label='HIST target (180s)'),
    ], fontsize=8, loc='upper right')

    ax.set_xlabel('Hour of Day (24h)')
    ax.set_ylabel('Mean Absolute Error (seconds)')
    ax.set_title('ETA Predictor — MAE by Hour of Day\n'
                 'Identifies which hours the model struggles with most',
                 pad=12)
    ax.set_xticks(range(6, 23))
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'eta_hourly_mae.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'eta_hourly_mae.png'}")


def plot_learning_curve(model):
    results = model.evals_result()

    fig, ax = plt.subplots(figsize=(10, 5))

    train_mae = results['validation_0']['mae']
    val_mae   = results['validation_1']['mae']
    rounds    = range(1, len(train_mae) + 1)

    ax.plot(rounds, train_mae, color=ACCENT,  linewidth=2, label='Train MAE')
    ax.plot(rounds, val_mae,   color=ACCENT2, linewidth=2, label='Val MAE')
    ax.axhline(90,  color=ACCENT3, linestyle='--', alpha=0.6, label='Target (90s)')
    ax.axvline(model.best_iteration, color='white', linestyle=':',
               alpha=0.5, label=f'Best round ({model.best_iteration})')

    ax.fill_between(rounds, train_mae, val_mae,
                    alpha=0.1, color=ACCENT2,
                    label='Train-Val gap (overfitting signal)')

    ax.set_xlabel('Boosting Round')
    ax.set_ylabel('Mean Absolute Error (seconds)')
    ax.set_title('XGBoost Learning Curve')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'eta_learning_curve.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {PLOTS_DIR / 'eta_learning_curve.png'}")


def plot_error_by_distance(X_test, y_test, y_pred):
    df_eval = X_test.copy()
    df_eval['actual']    = y_test.values
    df_eval['predicted'] = y_pred
    df_eval['abs_error'] = np.abs(df_eval['actual'] - df_eval['predicted'])
    df_eval['distance_bin'] = pd.cut(df_eval['distance_km'],
                                      bins=[0, 1, 2, 3, 5, 10],
                                      labels=['<1km','1-2km','2-3km','3-5km','>5km'])

    by_dist = df_eval.groupby('distance_bin', observed=True)['abs_error'].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_dist.index.astype(str), by_dist.values,
           color=ACCENT, alpha=0.85, edgecolor='none')
    ax.axhline(90, color=ACCENT3, linestyle='--',
               linewidth=1.5, label='90s target')
    ax.set_xlabel('Segment Distance')
    ax.set_ylabel('MAE (seconds)')
    ax.set_title('ETA MAE by Segment Distance\nLonger segments harder to predict?')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'eta_error_by_distance.png',
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()


# ── Step 6: Save ─────────────────────────────────────────────────

def save_model(model, mappings: dict, features: list):
    settings.models_path.mkdir(exist_ok=True)

    model.save_model(str(settings.models_path / 'eta_model.json'))

    mappings['features'] = features
    with open(settings.models_path / 'eta_mappings.pkl', 'wb') as f:
        pickle.dump(mappings, f)

    # Also save metadata for the API
    meta = {
        'model_type':    'xgboost_regressor',
        'target':        'actual_seconds',
        'features':      features,
        'n_features':    len(features),
        'best_iteration': int(model.best_iteration),
    }
    with open(settings.models_path / 'eta_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved: {settings.models_path / 'eta_model.json'}")
    print(f"Saved: {settings.models_path / 'eta_mappings.pkl'}")
    print(f"Saved: {settings.models_path / 'eta_meta.json'}")


# ── Main ──────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 50)
    print("YUGO — ETA PREDICTOR TRAINING")
    print("=" * 50)

    # 1. Load
    df_raw = load_data()

    # 2. Engineer features
    df = engineer_features(df_raw)
    print(f"\nFinal dataset shape: {df.shape}")

    # 3. Check minimum data
    n_segments = df.groupby(
        ['route_code', 'from_code', 'to_code']
    ).ngroups
    print(f"Unique segments: {n_segments}")

    if len(df) < 50:
        print("\nWARNING: Very few samples. Model may not generalise well.")
        print("Collect more field trial data before using in production.")

    # 4. Build mappings and split
    mappings = build_mappings(df)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    # 5. Train
    print("\nTraining XGBoost model...")
    model = train_model(X_train, y_train, X_test, y_test)
    print(f"Best iteration: {model.best_iteration}")

    # 6. Evaluate
    df_test_full = df.loc[X_test.index].reset_index(drop=True)
    results = evaluate(model, X_test, y_test, df_test_full)

    # 7. Visualise
    print("\nGenerating plots...")
    plot_feature_importance(model, FEATURES)
    plot_prediction_quality(y_test, results['y_pred'], results['hist_pred'])
    plot_hourly_mae(X_test, y_test, results['y_pred'])
    plot_learning_curve(model)
    plot_error_by_distance(X_test, y_test, results['y_pred'])

    # 8. Save
    save_model(model, mappings, FEATURES)

    print("\n✓ ETA model training complete.")
    print(f"  MAE: {results['ml_mae']:.1f}s vs "
          f"Historical baseline: {results['hist_mae']:.1f}s")
    print(f"  Plots saved to: {PLOTS_DIR}/")


if __name__ == '__main__':
    main()