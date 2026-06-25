import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"


def load_data(num_folds=8):

    X_folds = []
    y_folds = []
    for i in range(num_folds):
        X_folds.append(pd.read_csv(PROCESSED_DATA_DIR / f"X_selected_matrix_fold{i}.csv").values.astype(float))
        y_folds.append(pd.read_csv(PROCESSED_DATA_DIR / f"y_selected_fold{i}.csv")["y"].values.astype(int))


    return X_folds, y_folds


def normalize_data(X_train, X_test):
    # Ortalama ve standart sapma sadece train datasından hesaplanıyor.
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test


def one_hot(y, class_count=3):
    y_new = np.zeros((len(y), class_count))
    for i in range(len(y)):
        y_new[i, int(y[i])] = 1
    return y_new


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(z):
    # Büyük sayılarda taşma olmaması için max çıkarılıyor.
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def create_weights(input_size, hidden_size, output_size, seed=42):
    np.random.seed(seed)

    W1 = np.random.randn(input_size, hidden_size) * 0.01
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, output_size) * 0.01
    b2 = np.zeros((1, output_size))

    return W1, b1, W2, b2


def regularization_loss(W1, W2, reg_type, lamb):
    if reg_type == "ridge":
        return 0.5 * lamb * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
    elif reg_type == "lasso":
        return lamb * (np.sum(np.abs(W1)) + np.sum(np.abs(W2)))
    else:
        return 0


def regularization_grad(W, reg_type, lamb):
    if reg_type == "ridge":
        return lamb * W
    elif reg_type == "lasso":
        return lamb * np.sign(W)
    else:
        return 0


def get_class_weights(y_train):
    class_counts = np.bincount(y_train.astype(int), minlength=3)
    total = len(y_train)

    weights = np.zeros(3)
    for i in range(3):
        if class_counts[i] == 0:
            weights[i] = 1
        else:
            weights[i] = total / (3 * class_counts[i])

    return weights


def train_mlp(
    X_train,
    y_train,
    hidden_size=16,
    learning_rate=0.01,
    epoch=1000,
    reg_type="none",
    lamb=0,
    seed=42,
    balance_classes=True,
):
    input_size = X_train.shape[1]
    output_size = 3
    y_one_hot = one_hot(y_train, output_size)
    class_weights = get_class_weights(y_train)
    sample_weights = class_weights[y_train.astype(int)]
    if balance_classes == False:
        sample_weights = np.ones(len(y_train))

    W1, b1, W2, b2 = create_weights(input_size, hidden_size, output_size, seed)

    n = X_train.shape[0]
    weight_sum = np.sum(sample_weights)
    losses = []

    for i in range(epoch):
        # Forward propagation
        z1 = np.dot(X_train, W1) + b1
        a1 = relu(z1)
        z2 = np.dot(a1, W2) + b2
        probs = softmax(z2)

        # Loss değeri sadece takip için hesaplanıyor.
        if i % 50 == 0:
            probs_clip = np.clip(probs, 1e-12, 1)
            row_loss = np.sum(y_one_hot * np.log(probs_clip), axis=1)
            loss = -np.sum(sample_weights * row_loss) / weight_sum
            loss = loss + regularization_loss(W1, W2, reg_type, lamb)
            losses.append(loss)

        # Backpropagation
        dz2 = ((probs - y_one_hot) * sample_weights.reshape(-1, 1)) / weight_sum
        dW2 = np.dot(a1.T, dz2) + regularization_grad(W2, reg_type, lamb)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)
        dz1 = da1 * relu_derivative(z1)
        dW1 = np.dot(X_train.T, dz1) + regularization_grad(W1, reg_type, lamb)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W1 = W1 - learning_rate * dW1
        b1 = b1 - learning_rate * db1
        W2 = W2 - learning_rate * dW2
        b2 = b2 - learning_rate * db2

    return W1, b1, W2, b2, losses


def predict_proba(X, model):
    W1, b1, W2, b2 = model

    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)
    z2 = np.dot(a1, W2) + b2

    return softmax(z2)


def predict(X, model):
    probs = predict_proba(X, model)
    return np.argmax(probs, axis=1)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def confusion_matrix_manual(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for i in range(len(y_true)):
        cm[int(y_true[i]), int(y_pred[i])] += 1
    return cm


def total_confusion_matrix(results):
    return np.sum([r["confusion_matrix"] for r in results], axis=0)


def print_prediction_distribution(cm):
    class_names = ["Home Win", "Draw", "Away Win"]
    actual_counts = np.sum(cm, axis=1)
    predicted_counts = np.sum(cm, axis=0)

    print("\nActual class counts:")
    for i in range(3):
        print(f"{class_names[i]}: {actual_counts[i]}")

    print("\nPredicted class counts:")
    for i in range(3):
        print(f"{class_names[i]}: {predicted_counts[i]}")


def plot_confusion_matrix(cm, save_path="mlp_confusion_matrix.png"):
    labels = ["Home Win", "Draw", "Away Win"]

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("MLP Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1, 2], labels, rotation=25)
    plt.yticks([0, 1, 2], labels)
    plt.colorbar()

    for i in range(3):
        for j in range(3):
            color = "white" if cm[i, j] > np.max(cm) / 2 else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def macro_f1(y_true, y_pred):
    f1_values = []

    for cls in range(3):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))

        if tp + fp == 0:
            precision = 0
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 0
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        f1_values.append(f1)

    return np.mean(f1_values)


def draw_recall(y_true, y_pred):
    draw_index = y_true == 1
    if np.sum(draw_index) == 0:
        return 0
    return np.mean(y_pred[draw_index] == 1)


def log_loss(y_true, probs):
    y_hot = one_hot(y_true, 3)
    probs = np.clip(probs, 1e-12, 1 - 1e-12)
    return -np.mean(np.sum(y_hot * np.log(probs), axis=1))


def get_train_test_fold(X_folds, y_folds, fold_index):
    X_train_list = []
    y_train_list = []

    for i in range(len(X_folds)):
        if i != fold_index:
            X_train_list.append(X_folds[i])
            y_train_list.append(y_folds[i])

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    X_test = X_folds[fold_index]
    y_test = y_folds[fold_index]

    return X_train, y_train, X_test, y_test


def cross_validation_mlp(
    X_folds,
    y_folds,
    model_name,
    reg_type="none",
    lamb=0,
    hidden_size=16,
    learning_rate=0.01,
    epoch=1000,
):
    results = []

    for fold in range(len(X_folds)):
        X_train, y_train, X_test, y_test = get_train_test_fold(X_folds, y_folds, fold)
        X_train, X_test = normalize_data(X_train, X_test)

        W1, b1, W2, b2, losses = train_mlp(
            X_train,
            y_train,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            epoch=epoch,
            reg_type=reg_type,
            lamb=lamb,
            seed=100 + fold,
            balance_classes=True,
        )

        model = (W1, b1, W2, b2)
        probs = predict_proba(X_test, model)
        y_pred = np.argmax(probs, axis=1)

        results.append({
            "model": model_name,
            "fold": fold,
            "accuracy": accuracy(y_test, y_pred),
            "macro_f1": macro_f1(y_test, y_pred),
            "draw_recall": draw_recall(y_test, y_pred),
            "log_loss": log_loss(y_test, probs),
            "confusion_matrix": confusion_matrix_manual(y_test, y_pred),
        })

    return results


def t_value_95(df):
    # 95% confidence interval için t-table.
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }

    if df in table:
        return table[df]
    return 1.96


def confidence_interval(values):
    values = np.array(values)
    n = len(values)
    mean = np.mean(values)

    if n <= 1:
        return mean, mean, mean, 0

    std = np.std(values, ddof=1)
    sem = std / np.sqrt(n)
    t_val = t_value_95(n - 1)
    half_width = t_val * sem

    lower = mean - half_width
    upper = mean + half_width

    return mean, lower, upper, half_width


def print_one_model_report(name, results):
    accs = [r["accuracy"] for r in results]
    f1s = [r["macro_f1"] for r in results]
    draws = [r["draw_recall"] for r in results]
    losses = [r["log_loss"] for r in results]
    total_cm = np.sum([r["confusion_matrix"] for r in results], axis=0)

    mean, lower, upper, half = confidence_interval(accs)

    print(f"\n=== {name} ===")
    print("Fold accuracies:", [round(x, 4) for x in accs])
    print(f"Average accuracy: {np.mean(accs):.4f}")
    print(f"Average macro F1: {np.mean(f1s):.4f}")
    print(f"Average draw recall: {np.mean(draws):.4f}")
    print(f"Average log loss: {np.mean(losses):.4f}")
    print(f"95% CI for accuracy: [{lower:.4f}, {upper:.4f}] (half-width={half:.4f}, n={len(accs)})")
    print("Confusion matrix:")
    print(total_cm)


def print_summary(lasso_results, ridge_results, standard_results):
    lasso_acc = [r["accuracy"] for r in lasso_results]
    ridge_acc = [r["accuracy"] for r in ridge_results]
    standard_acc = [r["accuracy"] for r in standard_results]

    print("\n=== FOLD ACCURACY SUMMARY ===")
    for i in range(len(standard_acc)):
        print(
            f"Fold {i}: "
            f"Lasso MLP: {lasso_acc[i]:.4f}, "
            f"Ridge MLP: {ridge_acc[i]:.4f}, "
            f"Standard MLP: {standard_acc[i]:.4f}"
        )

    print(
        "\nAverage Accuracy -> "
        f"Lasso: {np.mean(lasso_acc):.4f}, "
        f"Ridge: {np.mean(ridge_acc):.4f}, "
        f"Standard: {np.mean(standard_acc):.4f}"
    )

    print("\n=== 95% CONFIDENCE INTERVALS ===")
    for name, scores in [("Lasso", lasso_acc), ("Ridge", ridge_acc), ("Standard", standard_acc)]:
        mean, lower, upper, half = confidence_interval(scores)
        print(f"{name}: mean={mean:.4f}, CI=[{lower:.4f}, {upper:.4f}], half-width={half:.4f}, n={len(scores)}")


def save_fold_metrics(all_results):
    rows = []

    for r in all_results:
        rows.append({
            "model": r["model"],
            "fold": r["fold"],
            "accuracy": r["accuracy"],
            "macro_f1": r["macro_f1"],
            "draw_recall": r["draw_recall"],
            "log_loss": r["log_loss"],
        })

    pd.DataFrame(rows).to_csv(METRICS_DIR / "mlp_fold_metrics.csv", index=False)


def plot_confidence(lasso_results, ridge_results, standard_results):
    names = ["Lasso MLP", "Ridge MLP", "Standard MLP"]
    scores = [
        [r["accuracy"] for r in lasso_results],
        [r["accuracy"] for r in ridge_results],
        [r["accuracy"] for r in standard_results],
    ]

    means = []
    errors = []

    for s in scores:
        mean, lower, upper, half = confidence_interval(s)
        means.append(mean)
        errors.append(half)

    x = np.arange(len(names))

    plt.figure(figsize=(9, 6))
    plt.bar(x, means, yerr=errors, capsize=10, color=["orange", "green", "steelblue"], alpha=0.85)

    for i in range(len(scores)):
        fold_scores = np.array(scores[i])
        jitter = np.linspace(-0.08, 0.08, len(fold_scores))
        plt.scatter(
            np.full(len(fold_scores), x[i]) + jitter,
            fold_scores,
            color="black",
            s=35,
            zorder=3
        )

    plt.xticks(x, names)
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.title("MLP Accuracy with 95% Confidence Intervals")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mlp_confidence_intervals.png", dpi=200)
    plt.close()


def lambda_sweep(X_folds, y_folds, lambda_values):
    standard_results = cross_validation_mlp(
        X_folds,
        y_folds,
        "Standard MLP",
        reg_type="none",
        lamb=0,
        hidden_size=16,
        learning_rate=0.01,
        epoch=1000,
    )
    standard_acc = np.mean([r["accuracy"] for r in standard_results])

    ridge_scores = []
    lasso_scores = []

    for lamb in lambda_values:
        ridge_results = cross_validation_mlp(
            X_folds,
            y_folds,
            "Ridge MLP",
            reg_type="ridge",
            lamb=lamb,
            hidden_size=16,
            learning_rate=0.01,
            epoch=1000,
        )
        ridge_acc = np.mean([r["accuracy"] for r in ridge_results])
        ridge_scores.append(ridge_acc)
        print(f"ridge lambda={lamb:.6f} -> mean accuracy={ridge_acc:.4f}")

        lasso_results = cross_validation_mlp(
            X_folds,
            y_folds,
            "Lasso MLP",
            reg_type="lasso",
            lamb=lamb,
            hidden_size=16,
            learning_rate=0.01,
            epoch=1000,
        )
        lasso_acc = np.mean([r["accuracy"] for r in lasso_results])
        lasso_scores.append(lasso_acc)
        print(f"lasso lambda={lamb:.6f} -> mean accuracy={lasso_acc:.4f}")

    return {
        "lambda": np.array(lambda_values),
        "standard": np.repeat(standard_acc, len(lambda_values)),
        "ridge": np.array(ridge_scores),
        "lasso": np.array(lasso_scores),
    }


def plot_lambda_results(results):
    plt.figure(figsize=(10, 6))
    plt.plot(results["lambda"], results["standard"], "--", label="Standard MLP")
    plt.plot(results["lambda"], results["ridge"], marker="o", label="Ridge MLP")
    plt.plot(results["lambda"], results["lasso"], marker="s", label="Lasso MLP")
    plt.xlabel("Lambda")
    plt.ylabel("Accuracy")
    plt.title("MLP Lambda Comparison")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mlp_lambda_accuracy_curve.png", dpi=200)
    plt.close()

    df = pd.DataFrame({
        "lambda": results["lambda"],
        "standard_mlp_accuracy": results["standard"],
        "ridge_mlp_accuracy": results["ridge"],
        "lasso_mlp_accuracy": results["lasso"],
    })
    df.to_csv(METRICS_DIR / "mlp_lambda_accuracy_curve.csv", index=False)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    X_folds, y_folds = load_data()

    standard_results = cross_validation_mlp(
        X_folds,
        y_folds,
        "Standard MLP",
        reg_type="none",
        lamb=0,
        hidden_size=16,
        learning_rate=0.01,
        epoch=1000,
    )

    ridge_results = cross_validation_mlp(
        X_folds,
        y_folds,
        "Ridge MLP",
        reg_type="ridge",
        lamb=0.002,
        hidden_size=16,
        learning_rate=0.01,
        epoch=1000,
    )

    lasso_results = cross_validation_mlp(
        X_folds,
        y_folds,
        "Lasso MLP",
        reg_type="lasso",
        lamb=0.0002,
        hidden_size=16,
        learning_rate=0.01,
        epoch=1000,
    )

    print_one_model_report("Standard MLP", standard_results)
    print_one_model_report("Ridge MLP", ridge_results)
    print_one_model_report("Lasso MLP", lasso_results)
    print_summary(lasso_results, ridge_results, standard_results)

    mlp_cm = total_confusion_matrix(standard_results)
    print("\nStandard MLP confusion matrix:")
    print(mlp_cm)
    print_prediction_distribution(mlp_cm)
    plot_confusion_matrix(mlp_cm, save_path=FIGURES_DIR / "mlp_confusion_matrix.png")
    print("MLP confusion matrix saved to mlp_confusion_matrix.png")

    all_results = standard_results + ridge_results + lasso_results
    save_fold_metrics(all_results)
    plot_confidence(lasso_results, ridge_results, standard_results)

    print("\n=== MLP LAMBDA SWEEP ===")
    lambda_values = np.linspace(0.00, 0.5, 10)
    sweep_results = lambda_sweep(X_folds, y_folds, lambda_values)
    plot_lambda_results(sweep_results)


if __name__ == "__main__":
    main()
