import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"



def load_selected_matrix_folds(num_folds=8):
    try:
        X_folds = []
        y_folds = []
        for i in range(num_folds):
            X_folds.append(pd.read_csv(PROCESSED_DATA_DIR / f"X_selected_matrix_fold{i}.csv").values.astype(float))
            y_folds.append(pd.read_csv(PROCESSED_DATA_DIR / f"y_selected_fold{i}.csv")["y"].values.astype(int))
    except FileNotFoundError:
        X_all = pd.read_csv(PROCESSED_DATA_DIR / "X_selected_matrix.csv").values.astype(float)
        y_all = pd.read_csv(PROCESSED_DATA_DIR / "Y_matrix.csv")["y"].values.astype(int)
        X_folds = np.array_split(X_all, num_folds)
        y_folds = np.array_split(y_all, num_folds)

    return X_folds, y_folds


def make_one_vs_rest_y(y_folds):
    y_zero = []
    y_one = []
    y_two = []

    for y in y_folds:
        y_zero.append(np.where(y == 0, 1.0, 0.0))
        y_one.append(np.where(y == 1, 1.0, 0.0))
        y_two.append(np.where(y == 2, 1.0, 0.0))

    return y_zero, y_one, y_two

# Ağaç düğümü sınıfı
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

# Karar ağacı sınıfı
class DecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2, gamma=0, lambda_=1, alpha=0, max_thresholds=20):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.gamma = gamma
        self.lambda_ = lambda_
        self.alpha = alpha
        self.max_thresholds = max_thresholds
        self.root = None

    # Ağacı eğit
    def fit(self, X, grad, hess):
        self.root = self._build_tree(X, grad, hess, depth=0)

    # Ağacı özyinelemeli olarak oluştur
    def _build_tree(self, X, grad, hess, depth):
        if depth >= self.max_depth or len(X) < self.min_samples_split:
            # Yaprak düğüm oluştur
            G = np.sum(grad)
            H = np.sum(hess)
            if np.abs(G) <= self.alpha:
                leaf_value = 0.0
            else:
                leaf_value = -np.sign(G) * (np.abs(G) - self.alpha) / (H + self.lambda_)
            return TreeNode(value=leaf_value)

        # En iyi bölünmeyi bul
        best_feature, best_threshold, best_gain = self._find_best_split(X, grad, hess)

        if best_gain <= self.gamma:
            # İyi bölünme yok, yaprak yap
            G = np.sum(grad)
            H = np.sum(hess)
            if np.abs(G) <= self.alpha:
                leaf_value = 0.0
            else:
                leaf_value = -np.sign(G) * (np.abs(G) - self.alpha) / (H + self.lambda_)
            return TreeNode(value=leaf_value)

        # Veriyi böl
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask

        left_node = self._build_tree(X[left_mask], grad[left_mask], hess[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], grad[right_mask], hess[right_mask], depth + 1)

        return TreeNode(feature=best_feature, threshold=best_threshold, left=left_node, right=right_node)

    # En iyi bölünmeyi ara
    def _find_best_split(self, X, grad, hess):
        best_gain = -np.inf
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            if len(thresholds) > self.max_thresholds:
                percentiles = np.linspace(5, 95, self.max_thresholds)
                thresholds = np.percentile(thresholds, percentiles)
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                # Kazanç hesapla
                G_L = np.sum(grad[left_mask])
                H_L = np.sum(hess[left_mask])
                G_R = np.sum(grad[right_mask])
                H_R = np.sum(hess[right_mask])

                gain = 0.5 * ((G_L**2 / (H_L + self.lambda_)) + (G_R**2 / (H_R + self.lambda_)) - ((G_L + G_R)**2 / (H_L + H_R + self.lambda_)))

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    # Tahmin yap
    def predict(self, X):
        return np.array([self._predict_sample(x) for x in X])

    # Tek örnek için tahmin
    def _predict_sample(self, x):
        node = self.root
        while node.left is not None:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

# XGBoost sınıflandırıcı sınıfı
class XGBoostClassifier:
    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3, gamma=0, lambda_=1, alpha=0, min_samples_split=2, balance_classes=True, max_thresholds=20):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.gamma = gamma
        self.lambda_ = lambda_
        self.alpha = alpha
        self.min_samples_split = min_samples_split
        self.balance_classes = balance_classes
        self.max_thresholds = max_thresholds
        self.trees = []

    # Modeli eğit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples = len(y)

        # Draw ve away sınıfları daha az olduğu için one-vs-rest modelde
        # pozitif sınıfa biraz daha ağırlık veriyoruz.
        positive_count = np.sum(y == 1)
        negative_count = np.sum(y == 0)
        if self.balance_classes and positive_count > 0:
            positive_weight = negative_count / positive_count
        else:
            positive_weight = 1.0

        sample_weight = np.where(y == 1, positive_weight, 1.0)

        weighted_mean = np.sum(sample_weight * y) / np.sum(sample_weight)
        weighted_mean = np.clip(weighted_mean, 1e-6, 1 - 1e-6)
        self.base_pred = np.log(weighted_mean / (1 - weighted_mean))
        pred = np.full(n_samples, self.base_pred)

        for _ in range(self.n_estimators):
            # Lojistik kayıp için gradyan ve hessian hesapla
            prob = 1 / (1 + np.exp(-pred))
            grad = (prob - y) * sample_weight
            hess = prob * (1 - prob) * sample_weight

            # Ağacı eğit
            tree = DecisionTree(
                max_depth=self.max_depth,
                gamma=self.gamma,
                lambda_=self.lambda_,
                alpha=self.alpha,
                min_samples_split=self.min_samples_split,
                max_thresholds=self.max_thresholds,
            )
            tree.fit(X, grad, hess)

            # Tahminleri güncelle
            pred += self.learning_rate * tree.predict(X)

            self.trees.append(tree)

    # Olasılık tahmin et
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.base_pred)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
        prob = 1 / (1 + np.exp(-pred))
        return np.column_stack([1 - prob, prob])

    # Sınıf tahmin et
    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)

# Ağaç yapısını çiz
def plot_tree_structure(node, x, y, layer_height, layer_width, ax, depth=0, feature_names=None):
    if node is None:
        return

    if node.left is None and node.right is None:
        # Yaprak düğüm
        label = f"Value:\n{node.value:.3f}"
        color = "lightblue"
    else:
        # Karar düğümü
        feat_name = f"x{node.feature}" if feature_names is None else feature_names[node.feature]
        label = f"{feat_name}\n≤ {node.threshold:.3f}"
        color = "lightgreen"

    # Düğümü çiz
    circle = plt.Circle((x, y), 0.08, color=color, ec="black", linewidth=1.8)
    ax.add_patch(circle)
    ax.text(x, y, label, ha="center", va="center", fontsize=9, weight="bold")

    # Çocuk bağlantıları çiz
    if node.left is not None:
        left_x = x - layer_width
        left_y = y - layer_height
        ax.plot([x, left_x], [y, left_y], "k-", linewidth=1.2, alpha=0.75)
        plot_tree_structure(node.left, left_x, left_y, layer_height, layer_width / 2, ax, depth + 1, feature_names)

    if node.right is not None:
        right_x = x + layer_width
        right_y = y - layer_height
        ax.plot([x, right_x], [y, right_y], "k-", linewidth=1.2, alpha=0.75)
        plot_tree_structure(node.right, right_x, right_y, layer_height, layer_width / 2, ax, depth + 1, feature_names)

# XGBoost ağaçlarını görselleştir
def visualize_xgboost_trees(model, save_path="xgboost_trees.png", max_trees=None, feature_names=None):
    n_trees = len(model.trees) if max_trees is None else min(max_trees, len(model.trees))

    # Alt grafik ızgarasını hesapla
    cols = min(3, n_trees)
    rows = (n_trees + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))

    # Tek alt grafik durumu
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    for idx, tree in enumerate(model.trees[:n_trees]):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]

        # Eksen sınırları ve görünüm
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.axis("off")
        ax.set_aspect("equal")

        # Ağacı çiz
        if tree.root is not None:
            plot_tree_structure(tree.root, 0, 0.9, 0.2, 0.3, ax, feature_names=feature_names)

        ax.set_title(f"Tree {idx + 1}", fontsize=12, weight="bold")

    # Kullanılmayan alt grafikleri gizle
    for idx in range(n_trees, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Trees visualization saved to {save_path}")
    plt.close()

# Model için ortalama doğruluk hesapla
def mean_accuracy_for_model_xgb(X_folds, y_folds, y_zero_folds, y_one_folds, y_two_folds, lambda_, alpha=0, n_estimators=10, learning_rate=0.1, max_depth=3, gamma=0):
    beta0 = xgb_logistic_regression(X_folds, y_zero_folds, n_estimators, learning_rate, max_depth, gamma, lambda_, alpha)
    beta1 = xgb_logistic_regression(X_folds, y_one_folds, n_estimators, learning_rate, max_depth, gamma, lambda_, alpha)
    beta2 = xgb_logistic_regression(X_folds, y_two_folds, n_estimators, learning_rate, max_depth, gamma, lambda_, alpha)
    fold_scores = evaluate_fold_models(X_folds, y_folds, beta0, beta1, beta2)
    return float(np.mean(fold_scores)), fold_scores

# Lambda taraması yap
def lambda_sweep_xgb(X_folds, y_folds, y_zero_folds, y_one_folds, y_two_folds, lambda_values, n_estimators=10, learning_rate=0.1, max_depth=3, gamma=0):
    accuracies = []
    for lmbda in lambda_values:
        mean_acc, _ = mean_accuracy_for_model_xgb(
            X_folds,
            y_folds,
            y_zero_folds,
            y_one_folds,
            y_two_folds,
            lambda_=lmbda,
            alpha=0,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            gamma=gamma,
        )
        accuracies.append(mean_acc)
        print(f"ridge lambda={lmbda:.4f} -> mean accuracy={mean_acc:.4f}")
    return {
        "lambda_values": np.asarray(lambda_values, dtype=float),
        "accuracy": np.asarray(accuracies, dtype=float),
    }

# Alpha taraması yap
def alpha_sweep_xgb(X_folds, y_folds, y_zero_folds, y_one_folds, y_two_folds, alpha_values, n_estimators=10, learning_rate=0.1, max_depth=3, gamma=0, lambda_=0.001):
    accuracies = []
    for alpha in alpha_values:
        mean_acc, _ = mean_accuracy_for_model_xgb(
            X_folds,
            y_folds,
            y_zero_folds,
            y_one_folds,
            y_two_folds,
            lambda_=lambda_,
            alpha=alpha,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            gamma=gamma,
        )
        accuracies.append(mean_acc)
        print(f"lasso alpha={alpha:.4f} -> mean accuracy={mean_acc:.4f}")
    return {
        "alpha_values": np.asarray(alpha_values, dtype=float),
        "accuracy": np.asarray(accuracies, dtype=float),
    }

# Lambda doğruluk eğrilerini çiz
def plot_lambda_accuracy_curves_xgb(sweep_results, save_path="xgb_lambda_accuracy_curve.png", show_plot=True):
    lambda_values = sweep_results["lambda_values"]
    accuracies = sweep_results["accuracy"]

    plt.figure(figsize=(10, 6))
    plt.plot(lambda_values, accuracies, marker="o", markersize=8, linewidth=2.2, color="#1f77b4", label="Ridge (L2)")
    plt.scatter(lambda_values, accuracies, s=100, c="#1f77b4", edgecolors="black", linewidths=0.8)
    plt.xlabel("Lambda")
    plt.ylabel("Accuracy")
    plt.title("XGBoost Mean Accuracy vs Lambda Regularization")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()

# Düzenlileştirme karşılaştırmasını çiz
def plot_regularization_comparison_xgb(ridge_results, lasso_results, save_path="xgb_regularization_comparison.png", show_plot=True):
    plt.figure(figsize=(10, 6))
    plt.plot(ridge_results["lambda_values"], ridge_results["accuracy"], marker="o", markersize=8, linewidth=2.2, color="#1f77b4", label="Ridge (L2)")
    plt.plot(lasso_results["alpha_values"], lasso_results["accuracy"], marker="s", markersize=8, linewidth=2.2, color="#d62728", label="Lasso (L1)")
    plt.scatter(ridge_results["lambda_values"], ridge_results["accuracy"], s=100, c="#1f77b4", edgecolors="black", linewidths=0.8)
    plt.scatter(lasso_results["alpha_values"], lasso_results["accuracy"], s=100, c="#d62728", edgecolors="black", linewidths=0.8)
    plt.xlabel("Regularization Strength")
    plt.ylabel("Accuracy")
    plt.title("XGBoost Lasso vs Ridge Regularization Comparison")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()

# XGBoost lojistik regresyon
def xgb_logistic_regression(X_folds, y_folds, n_estimators=10, learning_rate=0.1, max_depth=3, gamma=0, lambda_=1, alpha=0):
    num_folds = len(X_folds)
    betas = []

    for leave_out in range(num_folds):
        # Eğitim verilerini birleştir
        X_train = np.concatenate([
            fold.to_numpy(dtype=float) if hasattr(fold, "to_numpy") else np.asarray(fold, dtype=float)
            for i, fold in enumerate(X_folds) if i != leave_out
        ], axis=0)

        y_train = np.concatenate([
            np.asarray(fold, dtype=float).reshape(-1)
            for i, fold in enumerate(y_folds) if i != leave_out
        ], axis=0)

        model = XGBoostClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            gamma=gamma,
            lambda_=lambda_,
            alpha=alpha,
            balance_classes=True,
        )
        model.fit(X_train, y_train)
        betas.append(model)

    return betas

# Test fonksiyonu
def test(X, beta0, beta1, beta2, y):
    X_mat = X.to_numpy(dtype=float) if hasattr(X, 'to_numpy') else np.asarray(X, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat.reshape(1, -1)

    y_arr = np.asarray(y).reshape(-1).astype(int)

    prob0 = beta0.predict_proba(X_mat)[:, 1]
    prob1 = beta1.predict_proba(X_mat)[:, 1]
    prob2 = beta2.predict_proba(X_mat)[:, 1]
    predictions = np.argmax(np.column_stack([prob0, prob1, prob2]), axis=1)
    return float(np.mean(predictions == y_arr))


def predict_xgb_multiclass(X, beta0, beta1, beta2):
    X_mat = X.to_numpy(dtype=float) if hasattr(X, 'to_numpy') else np.asarray(X, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat.reshape(1, -1)

    prob0 = beta0.predict_proba(X_mat)[:, 1]
    prob1 = beta1.predict_proba(X_mat)[:, 1]
    prob2 = beta2.predict_proba(X_mat)[:, 1]
    return np.argmax(np.column_stack([prob0, prob1, prob2]), axis=1)


def make_confusion_matrix(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for i in range(len(y_true)):
        cm[int(y_true[i]), int(y_pred[i])] += 1
    return cm


def confusion_matrix_for_folds(X_folds, y_folds, beta0_list, beta1_list, beta2_list):
    all_y = []
    all_pred = []

    for fold in range(len(X_folds)):
        pred = predict_xgb_multiclass(
            X_folds[fold],
            beta0_list[fold],
            beta1_list[fold],
            beta2_list[fold],
        )
        all_pred.append(pred)
        all_y.append(np.asarray(y_folds[fold]).reshape(-1).astype(int))

    all_y = np.concatenate(all_y)
    all_pred = np.concatenate(all_pred)
    return make_confusion_matrix(all_y, all_pred)


def plot_confusion_matrix(cm, save_path="xgboost_confusion_matrix.png"):
    labels = ["Home Win", "Draw", "Away Win"]

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("XGBoost Confusion Matrix")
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


def print_prediction_distribution(cm):
    class_names = ["Home Win", "Draw", "Away Win"]
    predicted_counts = np.sum(cm, axis=0)
    actual_counts = np.sum(cm, axis=1)

    print("\nActual class counts:")
    for i in range(3):
        print(f"{class_names[i]}: {actual_counts[i]}")

    print("\nPredicted class counts:")
    for i in range(3):
        print(f"{class_names[i]}: {predicted_counts[i]}")

# Katlama modellerini değerlendir
def evaluate_fold_models(X_folds, y_folds, beta0_list, beta1_list, beta2_list):
    num_folds = len(X_folds)

    success_rates = []
    for fold_idx in range(num_folds):
        fold_score = test(
            X_folds[fold_idx],
            beta0_list[fold_idx],
            beta1_list[fold_idx],
            beta2_list[fold_idx],
            y_folds[fold_idx]
        )
        success_rates.append(fold_score)
    return success_rates

# t dağılımı için kritik değer hesapla
def t_critical_95(df):
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042
    }
    if df <= 0:
        return 0.0
    if df in t_table:
        return t_table[df]
    return 1.96

# Fold doğrulukları için güven aralığı hesapla
def confidence_interval(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))

    if n < 2:
        return {
            "mean": mean,
            "std": 0.0,
            "sem": 0.0,
            "half_width": 0.0,
            "lower": mean,
            "upper": mean,
            "confidence": confidence,
            "n": n,
        }

    std = float(np.std(values, ddof=1))
    sem = std / np.sqrt(n)
    if np.isclose(confidence, 0.95):
        critical = t_critical_95(n - 1)
    else:
        critical = 1.96

    half_width = critical * sem
    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "half_width": half_width,
        "lower": mean - half_width,
        "upper": mean + half_width,
        "confidence": confidence,
        "n": n,
    }

# Güven aralıklarını yazdır
def print_confidence_intervals(model_scores, confidence=0.95):
    confidence_pct = int(confidence * 100)
    print(f"\n=== {confidence_pct}% CONFIDENCE INTERVALS ===")
    for model_name, scores in model_scores.items():
        stats = confidence_interval(scores, confidence=confidence)
        print(
            f"{model_name}: mean={stats['mean']:.4f}, "
            f"CI=[{stats['lower']:.4f}, {stats['upper']:.4f}], "
            f"half-width={stats['half_width']:.4f}, n={stats['n']}"
        )


def print_xgb_summary(lasso_scores, ridge_scores, standard_scores, confidence=0.95):
    print("\n=== FOLD ACCURACY SUMMARY ===")
    for i in range(len(standard_scores)):
        print(
            f"Fold {i}: "
            f"Lasso XGBoost: {lasso_scores[i]:.4f}, "
            f"Ridge XGBoost: {ridge_scores[i]:.4f}, "
            f"Standard XGBoost: {standard_scores[i]:.4f}"
        )

    print(
        "\nAverage Accuracy -> "
        f"Lasso: {np.mean(lasso_scores):.4f}, "
        f"Ridge: {np.mean(ridge_scores):.4f}, "
        f"Standard: {np.mean(standard_scores):.4f}"
    )

    confidence_pct = int(confidence * 100)
    print(f"\n=== {confidence_pct}% CONFIDENCE INTERVALS ===")
    for name, scores in [
        ("Lasso", lasso_scores),
        ("Ridge", ridge_scores),
        ("Standard", standard_scores),
    ]:
        stats = confidence_interval(scores, confidence=confidence)
        print(
            f"{name}: mean={stats['mean']:.4f}, "
            f"CI=[{stats['lower']:.4f}, {stats['upper']:.4f}], "
            f"half-width={stats['half_width']:.4f}, n={stats['n']}"
        )


def train_xgb_and_get_scores(
    X_folds,
    y_folds,
    y_zero_folds,
    y_one_folds,
    y_two_folds,
    lambda_value=0.0,
    alpha_value=0.0,
    n_estimators=5,
    learning_rate=0.1,
    max_depth=3,
):
    beta0 = xgb_logistic_regression(
        X_folds,
        y_zero_folds,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        gamma=0,
        lambda_=lambda_value,
        alpha=alpha_value,
    )
    beta1 = xgb_logistic_regression(
        X_folds,
        y_one_folds,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        gamma=0,
        lambda_=lambda_value,
        alpha=alpha_value,
    )
    beta2 = xgb_logistic_regression(
        X_folds,
        y_two_folds,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        gamma=0,
        lambda_=lambda_value,
        alpha=alpha_value,
    )

    scores = evaluate_fold_models(X_folds, y_folds, beta0, beta1, beta2)
    return beta0, beta1, beta2, scores

# Güven aralığı grafiği çiz
def plot_confidence_intervals(model_scores, confidence=0.95, save_path="xgboost_confidence_intervals.png", show_plot=True):
    confidence_pct = int(confidence * 100)
    model_names = list(model_scores.keys())
    stats_list = [confidence_interval(model_scores[name], confidence=confidence) for name in model_names]
    means = [item["mean"] for item in stats_list]
    half_widths = [item["half_width"] for item in stats_list]

    x = np.arange(len(model_names))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    plt.figure(figsize=(9, 6))
    plt.bar(x, means, yerr=half_widths, capsize=10, color=colors[:len(model_names)], alpha=0.8)

    for idx, name in enumerate(model_names):
        fold_scores = np.asarray(model_scores[name], dtype=float)
        jitter = np.linspace(-0.08, 0.08, len(fold_scores)) if len(fold_scores) > 1 else np.array([0.0])
        plt.scatter(np.full(len(fold_scores), idx) + jitter, fold_scores, color="black", s=35, zorder=3)

    plt.xticks(x, model_names)
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.0)
    plt.title(f"XGBoost Accuracy with {confidence_pct}% Confidence Intervals")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()

# XGBoost test fonksiyonu
def test_xgb(X, models, y):
    X_mat = X.to_numpy(dtype=float) if hasattr(X, 'to_numpy') else np.asarray(X, dtype=float)
    y_arr = np.asarray(y).reshape(-1).astype(int)

    predictions = []
    for model in models:
        pred = model.predict(X_mat)
        predictions.append(pred)

# Çok sınıflı XGBoost için

# Bir-vs-diğer XGBoost eğitimi
def train_ovr_xgb(X_folds, y_zero_folds, y_one_folds, y_two_folds, n_estimators=5, learning_rate=0.1, max_depth=3, gamma=0, lambda_=1):
    beta0 = xgb_logistic_regression(X_folds, y_zero_folds, n_estimators, learning_rate, max_depth, gamma, lambda_)
    beta1 = xgb_logistic_regression(X_folds, y_one_folds, n_estimators, learning_rate, max_depth, gamma, lambda_)
    beta2 = xgb_logistic_regression(X_folds, y_two_folds, n_estimators, learning_rate, max_depth, gamma, lambda_)
    return beta0, beta1, beta2

# Çok sınıflı XGBoost testi
def test_xgb_multiclass(X, beta0, beta1, beta2, y):
    X_mat = X.to_numpy(dtype=float) if hasattr(X, 'to_numpy') else np.asarray(X, dtype=float)
    y_arr = np.asarray(y).reshape(-1).astype(int)

    prob0 = beta0.predict_proba(X_mat)[:, 1]
    prob1 = beta1.predict_proba(X_mat)[:, 1]
    prob2 = beta2.predict_proba(X_mat)[:, 1]

    predictions = np.argmax(np.column_stack([prob0, prob1, prob2]), axis=1)
    return float(np.mean(predictions == y_arr))

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    X, y_folds = load_selected_matrix_folds()
    y_zero_vs_rest, y_one_vs_rest, y_two_vs_rest = make_one_vs_rest_y(y_folds)

    # Standart modelde regularization yok.
    beta0_standard, beta1_standard, beta2_standard, standard_scores = train_xgb_and_get_scores(
        X,
        y_folds,
        y_zero_vs_rest,
        y_one_vs_rest,
        y_two_vs_rest,
        lambda_value=0.0,
        alpha_value=0.0,
        n_estimators=5,
        learning_rate=0.1,
        max_depth=3,
    )

    # Ridge modelde lambda kullanılıyor.
    beta0_ridge, beta1_ridge, beta2_ridge, ridge_scores = train_xgb_and_get_scores(
        X,
        y_folds,
        y_zero_vs_rest,
        y_one_vs_rest,
        y_two_vs_rest,
        lambda_value=1.0,
        alpha_value=0.0,
        n_estimators=5,
        learning_rate=0.1,
        max_depth=3,
    )

    # Lasso modelde alpha kullanılıyor.
    beta0_lasso, beta1_lasso, beta2_lasso, lasso_scores = train_xgb_and_get_scores(
        X,
        y_folds,
        y_zero_vs_rest,
        y_one_vs_rest,
        y_two_vs_rest,
        lambda_value=0.001,
        alpha_value=1.0,
        n_estimators=5,
        learning_rate=0.1,
        max_depth=3,
    )

    print_xgb_summary(lasso_scores, ridge_scores, standard_scores, confidence=0.95)

    cm = confusion_matrix_for_folds(
        X,
        y_folds,
        beta0_standard,
        beta1_standard,
        beta2_standard,
    )
    print("\nStandard XGBoost confusion matrix:")
    print(cm)
    print_prediction_distribution(cm)
    plot_confusion_matrix(cm, save_path=FIGURES_DIR / "xgboost_confusion_matrix.png")

    model_scores = {
        "Lasso XGBoost": lasso_scores,
        "Ridge XGBoost": ridge_scores,
        "Standard XGBoost": standard_scores,
    }
    plot_confidence_intervals(
        model_scores,
        confidence=0.95,
        save_path=FIGURES_DIR / "xgboost_confidence_intervals.png",
        show_plot=False,
    )

    print("\n=== VISUALIZING XGBOOST TREES ===")
    visualize_xgboost_trees(beta0_standard[0], save_path=FIGURES_DIR / "xgboost_trees_class0.png", max_trees=5)
    visualize_xgboost_trees(beta0_standard[0], save_path=FIGURES_DIR / "xgboost_home_tree.png", max_trees=5)
    visualize_xgboost_trees(beta1_standard[0], save_path=FIGURES_DIR / "xgboost_trees_class1.png", max_trees=5)
    visualize_xgboost_trees(beta1_standard[0], save_path=FIGURES_DIR / "xgboost_draw_tree.png", max_trees=5)
    visualize_xgboost_trees(beta2_standard[0], save_path=FIGURES_DIR / "xgboost_trees_class2.png", max_trees=5)
    visualize_xgboost_trees(beta2_standard[0], save_path=FIGURES_DIR / "xgboost_away_tree.png", max_trees=5)

    print("\n=== XGBOOST LAMBDA SWEEP ===")
    lambda_values = np.linspace(0.0, 3.0, 7)
    ridge_results = lambda_sweep_xgb(
        X,
        y_folds,
        y_zero_vs_rest,
        y_one_vs_rest,
        y_two_vs_rest,
        lambda_values,
        n_estimators=3,
        learning_rate=0.1,
        max_depth=3,
        gamma=0,
    )
    plot_lambda_accuracy_curves_xgb(
        ridge_results,
        save_path=FIGURES_DIR / "xgb_ridge_accuracy_curve.png",
        show_plot=False,
    )

    lasso_values = np.linspace(0.0, 3.0, 7)
    lasso_results = alpha_sweep_xgb(
        X,
        y_folds,
        y_zero_vs_rest,
        y_one_vs_rest,
        y_two_vs_rest,
        lasso_values,
        n_estimators=3,
        learning_rate=0.1,
        max_depth=3,
        gamma=0,
        lambda_=0.001,
    )
    plot_regularization_comparison_xgb(
        ridge_results,
        lasso_results,
        save_path=FIGURES_DIR / "xgb_lasso_vs_ridge.png",
        show_plot=False,
    )

    np.savetxt(
        METRICS_DIR / "xgboost_ridge_accuracy_curve.csv",
        np.column_stack([ridge_results["lambda_values"], ridge_results["accuracy"]]),
        delimiter=",",
        header="lambda,xgb_ridge_accuracy",
        comments="",
    )
    np.savetxt(
        METRICS_DIR / "xgboost_lasso_accuracy_curve.csv",
        np.column_stack([lasso_results["alpha_values"], lasso_results["accuracy"]]),
        delimiter=",",
        header="alpha,xgb_lasso_accuracy",
        comments="",
    )
    print("\nXGBoost outputs saved.")
    print("XGBoost confusion matrix saved to xgboost_confusion_matrix.png")


if __name__ == "__main__":
    main()
