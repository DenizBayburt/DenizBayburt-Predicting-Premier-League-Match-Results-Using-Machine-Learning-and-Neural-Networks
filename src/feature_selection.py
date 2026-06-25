import csv
import numpy as np
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FEATURE_SELECTION_DIR = PROJECT_ROOT / "outputs" / "feature_selection"

TARGET_FEATURE_COUNT = 50
CORRELATION_THRESHOLD = 0.90
NUM_FOLDS = 8
SHADOW_PERCENTILE = 95
RANDOM_STATE = 42


def safe_standardize(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0.0] = 1.0
    return (X - mean) / std


def anova_f_scores(X, y, num_classes=3):
    overall_mean = X.mean(axis=0)
    between = np.zeros(X.shape[1], dtype=float)
    within = np.zeros(X.shape[1], dtype=float)

    for cls in range(num_classes):
        mask = y == cls
        if not np.any(mask):
            continue
        X_cls = X[mask]
        cls_mean = X_cls.mean(axis=0)
        between += X_cls.shape[0] * (cls_mean - overall_mean) ** 2
        within += ((X_cls - cls_mean) ** 2).sum(axis=0)

    df_between = max(num_classes - 1, 1)
    df_within = max(len(y) - num_classes, 1)
    return (between / df_between) / (within / df_within + 1e-12)


def draw_separation_scores(X, y):
    draw_mask = y == 1
    non_draw_mask = ~draw_mask
    if draw_mask.sum() == 0 or non_draw_mask.sum() == 0:
        return np.zeros(X.shape[1], dtype=float)

    draw_mean = X[draw_mask].mean(axis=0)
    non_draw_mean = X[non_draw_mask].mean(axis=0)
    draw_var = X[draw_mask].var(axis=0)
    non_draw_var = X[non_draw_mask].var(axis=0)
    pooled = np.sqrt(0.5 * (draw_var + non_draw_var)) + 1e-12
    return np.abs(draw_mean - non_draw_mean) / pooled


def discretized_mutual_information_scores(X, y, num_bins=8, num_classes=3):
    scores = np.zeros(X.shape[1], dtype=float)
    y = y.astype(int)
    class_counts = np.bincount(y, minlength=num_classes).astype(float)
    p_y = class_counts / len(y)

    for feature_idx in range(X.shape[1]):
        values = X[:, feature_idx]
        if np.all(values == values[0]):
            continue

        edges = np.quantile(values, np.linspace(0.0, 1.0, num_bins + 1))
        edges = np.unique(edges)
        if len(edges) <= 2:
            continue

        bins = np.digitize(values, edges[1:-1], right=True)
        mi = 0.0
        for bin_idx in range(len(edges) - 1):
            bin_mask = bins == bin_idx
            if not np.any(bin_mask):
                continue
            p_bin = bin_mask.mean()
            bin_class_counts = np.bincount(y[bin_mask], minlength=num_classes).astype(float)
            p_y_given_bin = bin_class_counts / bin_mask.sum()
            for cls in range(num_classes):
                if p_y_given_bin[cls] > 0.0 and p_y[cls] > 0.0:
                    mi += p_bin * p_y_given_bin[cls] * np.log(p_y_given_bin[cls] / p_y[cls])
        scores[feature_idx] = mi

    return scores


def normalize_scores(scores):
    scores = np.asarray(scores, dtype=float)
    if np.all(scores == scores[0]):
        return np.zeros_like(scores)
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)


def composite_feature_scores(X, y):
    X_std = safe_standardize(X)
    anova = anova_f_scores(X_std, y)
    draw = draw_separation_scores(X_std, y)
    mutual_info = discretized_mutual_information_scores(X_std, y)

    composite = (
        0.45 * normalize_scores(anova) +
        0.35 * normalize_scores(draw) +
        0.20 * normalize_scores(mutual_info)
    )
    return composite, anova, draw, mutual_info


def make_shadow_features(X, rng):
    shadow = X.copy()
    for col_idx in range(shadow.shape[1]):
        rng.shuffle(shadow[:, col_idx])
    return shadow


def boruta_like_scores(X, y, rng):
    shadow = make_shadow_features(X, rng)
    combined = np.concatenate([X, shadow], axis=1)
    combined_scores, _, _, _ = composite_feature_scores(combined, y)
    real_scores = combined_scores[:X.shape[1]]
    shadow_scores = combined_scores[X.shape[1]:]
    shadow_threshold = np.percentile(shadow_scores, SHADOW_PERCENTILE)
    accepted = real_scores > shadow_threshold
    return real_scores, accepted, shadow_threshold


def correlation_prune(X, feature_names, scores, target_count, threshold):
    order = np.argsort(scores)[::-1]
    selected = []
    selected_indices = []

    for idx in order:
        if len(selected_indices) >= target_count:
            break
        if np.std(X[:, idx]) == 0.0:
            continue

        keep = True
        for selected_idx in selected_indices:
            corr = np.corrcoef(X[:, idx], X[:, selected_idx])[0, 1]
            if np.isnan(corr):
                corr = 0.0
            if abs(corr) >= threshold:
                keep = False
                break

        if keep:
            selected_indices.append(idx)
            selected.append(feature_names[idx])

    return selected_indices, selected


def fold_stability_selection(X, y, feature_names):
    fold_indices = np.array_split(np.arange(len(y)), NUM_FOLDS)
    selection_counts = np.zeros(len(feature_names), dtype=int)
    shadow_accept_counts = np.zeros(len(feature_names), dtype=int)
    score_sums = np.zeros(len(feature_names), dtype=float)
    shadow_thresholds = []

    for fold_idx in range(NUM_FOLDS):
        train_idx = np.concatenate([
            fold_indices[i] for i in range(NUM_FOLDS) if i != fold_idx
        ])

        rng = np.random.default_rng(RANDOM_STATE + fold_idx)
        scores, accepted, shadow_threshold = boruta_like_scores(
            X[train_idx],
            y[train_idx],
            rng,
        )
        shadow_thresholds.append(shadow_threshold)
        shadow_accept_counts += accepted.astype(int)

        boruta_scores = scores.copy()
        boruta_scores[~accepted] *= 0.25
        selected_indices, _ = correlation_prune(
            X[train_idx],
            feature_names,
            boruta_scores,
            TARGET_FEATURE_COUNT,
            CORRELATION_THRESHOLD,
        )

        selection_counts[selected_indices] += 1
        score_sums += scores

    avg_scores = score_sums / NUM_FOLDS
    return selection_counts, shadow_accept_counts, avg_scores, np.array(shadow_thresholds)


def final_feature_selection(X, y, feature_names, selection_counts, shadow_accept_counts, avg_scores):
    stability_score = selection_counts / NUM_FOLDS
    shadow_stability = shadow_accept_counts / NUM_FOLDS
    final_scores = (
        0.50 * shadow_stability +
        0.30 * stability_score +
        0.20 * normalize_scores(avg_scores)
    )
    selected_indices, selected_features = correlation_prune(
        X,
        feature_names,
        final_scores,
        TARGET_FEATURE_COUNT,
        CORRELATION_THRESHOLD,
    )
    return selected_indices, selected_features, final_scores


def save_feature_selection_outputs(
    X_df,
    y,
    feature_names,
    selection_counts,
    shadow_accept_counts,
    avg_scores,
    final_scores,
    selected_features,
    shadow_thresholds,
):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected_features)
    rows = sorted(
        [
            {
                "feature": feature,
                "selected": feature in selected_set,
                "selection_count": int(selection_counts[idx]),
                "stability": selection_counts[idx] / NUM_FOLDS,
                "shadow_accept_count": int(shadow_accept_counts[idx]),
                "shadow_stability": shadow_accept_counts[idx] / NUM_FOLDS,
                "avg_score": float(avg_scores[idx]),
                "final_score": float(final_scores[idx]),
            }
            for idx, feature in enumerate(feature_names)
        ],
        key=lambda row: (row["selected"], row["final_score"], row["stability"]),
        reverse=True,
    )

    with open(FEATURE_SELECTION_DIR / "feature_selection_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature",
                "selected",
                "selection_count",
                "stability",
                "shadow_accept_count",
                "shadow_stability",
                "avg_score",
                "final_score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(FEATURE_SELECTION_DIR / "selected_features.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature"])
        for feature in selected_features:
            writer.writerow([feature])

    with open(FEATURE_SELECTION_DIR / "feature_selection_shadow_thresholds.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "shadow_threshold"])
        for fold_idx, threshold in enumerate(shadow_thresholds):
            writer.writerow([fold_idx, threshold])

    X_selected_df = X_df[selected_features].copy()
    X_selected_with_bias_df = X_selected_df.copy()
    X_selected_with_bias_df.insert(0, "x_0", 1.0)

    X_selected_df.to_csv(PROCESSED_DATA_DIR / "X_selected_matrix.csv", index=False)
    X_selected_with_bias_df.to_csv(PROCESSED_DATA_DIR / "X_selected_matrix_with_bias.csv", index=False)

    X_selected_values = X_selected_with_bias_df.to_numpy(dtype=float)
    y_splits = np.array_split(y, NUM_FOLDS)
    X_splits = np.array_split(X_selected_values, NUM_FOLDS)

    for fold_idx, (X_fold, y_fold) in enumerate(zip(X_splits, y_splits)):
        pd.DataFrame(X_fold, columns=X_selected_with_bias_df.columns).to_csv(
            PROCESSED_DATA_DIR / f"X_selected_matrix_fold{fold_idx}.csv",
            index=False,
        )
        pd.DataFrame({"y": y_fold}).to_csv(
            PROCESSED_DATA_DIR / f"y_selected_fold{fold_idx}.csv",
            index=False,
        )


def main():
    X_df = pd.read_csv(PROCESSED_DATA_DIR / "X_matrix.csv")
    y = pd.read_csv(PROCESSED_DATA_DIR / "Y_matrix.csv")["y"].to_numpy(dtype=int)

    if "x_0" in X_df.columns:
        X_df = X_df.drop(columns=["x_0"])

    feature_names = X_df.columns.to_numpy()
    X = X_df.to_numpy(dtype=float)

    selection_counts, shadow_accept_counts, avg_scores, shadow_thresholds = fold_stability_selection(
        X,
        y,
        feature_names,
    )
    selected_indices, selected_features, final_scores = final_feature_selection(
        X,
        y,
        feature_names,
        selection_counts,
        shadow_accept_counts,
        avg_scores,
    )

    save_feature_selection_outputs(
        X_df,
        y,
        feature_names,
        selection_counts,
        shadow_accept_counts,
        avg_scores,
        final_scores,
        selected_features,
        shadow_thresholds,
    )

    print("=== FEATURE SELECTION SUMMARY ===")
    print("Input feature count:", len(feature_names))
    print("Selected feature count:", len(selected_features))
    print("Correlation threshold:", CORRELATION_THRESHOLD)
    print("Target feature count:", TARGET_FEATURE_COUNT)
    print("Shadow threshold percentile:", SHADOW_PERCENTILE)
    print("Mean shadow threshold:", float(np.mean(shadow_thresholds)))
    print("\nSelected features:")
    for feature in selected_features:
        print(feature)
    print("\nSaved feature_selection_scores.csv")
    print("Saved selected_features.csv")
    print("Saved feature_selection_shadow_thresholds.csv")
    print("Saved X_selected_matrix.csv")
    print("Saved X_selected_matrix_with_bias.csv")
    print("Saved X_selected_matrix_fold*.csv")


if __name__ == "__main__":
    main()
