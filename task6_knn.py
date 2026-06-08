"""Task 6: K-Nearest Neighbors (KNN) classification on the Iris dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = Path(__file__).with_name("Iris.csv")
OUTPUT_DIR = Path(__file__).with_name("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df


def prepare_features(df: pd.DataFrame):
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Species"])
    X = df.drop(columns=["Species"])
    return X, y, label_encoder


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def plot_k_values(X_train, X_test, y_train, y_test):
    accuracy_scores = []
    k_values = range(1, 21)

    for k in k_values:
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        accuracy_scores.append(accuracy_score(y_test, pred))

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), accuracy_scores, marker="o")
    plt.xlabel("K Value")
    plt.ylabel("Accuracy")
    plt.title("K Value vs Accuracy")
    plt.xticks(list(k_values))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "k_value_vs_accuracy.png", dpi=150)
    plt.close()

    best_index = int(np.argmax(accuracy_scores))
    return list(k_values)[best_index], accuracy_scores[best_index]


def plot_decision_boundary(df: pd.DataFrame, label_encoder: LabelEncoder):
    X_vis = df[["SepalLengthCm", "SepalWidthCm"]]
    y_vis = label_encoder.transform(df["Species"])

    scaler = StandardScaler()
    X_vis_scaled = scaler.fit_transform(X_vis)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_vis_scaled, y_vis)

    plt.figure(figsize=(8, 6))
    DecisionBoundaryDisplay.from_estimator(
        model,
        X_vis_scaled,
        response_method="predict",
        cmap=plt.cm.coolwarm,
        alpha=0.35,
    )

    scatter = plt.scatter(X_vis_scaled[:, 0], X_vis_scaled[:, 1], c=y_vis, cmap=plt.cm.coolwarm, edgecolor="k")
    plt.xlabel("SepalLengthCm (scaled)")
    plt.ylabel("SepalWidthCm (scaled)")
    plt.title("KNN Decision Boundary")
    plt.legend(*scatter.legend_elements(), title="Species", loc="best")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_boundary.png", dpi=150)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    print(df.head())

    X, y, label_encoder = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    knn = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]
    )
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    plot_confusion_matrix(y_test, y_pred, label_encoder.classes_)

    best_k, best_accuracy = plot_k_values(X_train, X_test, y_train, y_test)
    print(f"Best K from sweep: {best_k} with accuracy {best_accuracy:.4f}")

    plot_decision_boundary(df, label_encoder)
    print(f"Plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
