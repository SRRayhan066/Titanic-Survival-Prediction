from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)

        fpr, tpr, thresholds = roc_curve(y_test, proba)
        best_idx = (tpr - fpr).argmax()
        best_threshold = thresholds[best_idx]

        y_pred = (proba >= best_threshold).astype(int)

        print(f"\n--- {name} ---")
        print(f"Best Threshold: {best_threshold:.2f}")
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("ROC-AUC:", auc)
        print(classification_report(y_test, y_pred))

        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
        plt.scatter(fpr[best_idx], tpr[best_idx], marker='o', label=f"{name} best threshold={best_threshold:.2f}")

    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig('images/roc_curve.png')
    print("\nROC curve saved to images/roc_curve.png")
