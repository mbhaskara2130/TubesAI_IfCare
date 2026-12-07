import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split


def load_features(path: str, with_interaction: bool = False):
    df = pd.read_csv(path)
    print(f"Baris awal: {len(df)} | Duplikat: {df.duplicated().sum()}")
    df = df.drop_duplicates()

    X = pd.get_dummies(
        df.drop(columns=["charges"]),
        columns=["sex", "smoker", "region"],
        drop_first=True,
        dtype=float,
    )
    if with_interaction:
        X["smoker_x_bmi"] = X["smoker_yes"] * X["bmi"]
    return X, df["charges"]


def evaluate(X, y, label: str, test_size: float = 0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()

    print(f"\n=== {label} (split {int((1-test_size)*100)}:{int(test_size*100)}) ===")
    print(f"R2 test : {r2_score(y_test, y_pred):.4f} | 5-fold CV R2: {cv_r2:.4f}")
    print(f"MAE     : ${mean_absolute_error(y_test, y_pred):,.2f}")
    print(f"RMSE    : ${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")
    return model, X_train.columns, y_test, y_pred


if __name__ == "__main__":
    X_base, y = load_features("Dataset/insurance.csv", with_interaction=False)
    evaluate(X_base, y, "Baseline", test_size=0.2)
    evaluate(X_base, y, "Baseline", test_size=0.3)

    X_int, y_int = load_features("Dataset/insurance.csv", with_interaction=True)
    _, _, y_test, y_pred = evaluate(X_int, y_int, "Baseline + smoker*bmi", test_size=0.2)

    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].scatter(y_test, y_pred, alpha=0.5)
    lims = [0, max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set_title("Actual vs Predicted (USD/tahun)")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    axes[1].scatter(y_pred, residuals, alpha=0.5)
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_title("Residual Plot")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig("evaluasi_ifcare.png", dpi=150)
    print("\nGrafik disimpan ke evaluasi_ifcare.png")