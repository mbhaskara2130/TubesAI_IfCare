from train_eval import load_features
import pandas as pd
from sklearn.linear_model import LinearRegression

VALID_SEX = {"male", "female"}
VALID_SMOKER = {"yes", "no"}
VALID_REGION = {"northeast", "northwest", "southeast", "southwest"}


def ask_choice(prompt: str, valid: set[str]) -> str:
    while True:
        val = input(prompt).strip().lower()
        if val in valid:
            return val
        print(f"Pilih salah satu: {', '.join(sorted(valid))}")


def main():
    X, y = load_features("Dataset/insurance.csv", with_interaction=True)
    model = LinearRegression().fit(X, y)

    age = int(input("Usia (tahun): "))
    sex = ask_choice("Jenis kelamin (male/female): ", VALID_SEX)
    bmi = float(input("BMI (mis. 24.5): "))
    children = int(input("Jumlah tanggungan anak: "))
    smoker = ask_choice("Perokok? (yes/no): ", VALID_SMOKER)
    region = ask_choice("Region AS (northeast/northwest/southeast/southwest): ", VALID_REGION)

    row = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }])
    row_enc = pd.get_dummies(row, dtype=float)
    row_enc["smoker_x_bmi"] = (1.0 if smoker == "yes" else 0.0) * bmi
    row_enc = row_enc.reindex(columns=X.columns, fill_value=0.0)

    raw_pred = float(model.predict(row_enc)[0])
    tahunan = max(0.0, raw_pred)

    print(f"\nPrediksi mentah : ${raw_pred:,.2f}/tahun")
    print(f"Estimasi IfCare : ${tahunan:,.2f}/tahun (${tahunan / 12:,.2f}/bulan)")
    if raw_pred < 0:
        print("Catatan: nilai mentah negatif dipotong ke $0 (keterbatasan ekstrapolasi linear).")


if __name__ == "__main__":
    main()