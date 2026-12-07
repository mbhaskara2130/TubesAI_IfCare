# IfCare

Prediksi estimasi biaya asuransi kesehatan tahunan menggunakan Regresi Linear (`Dataset/insurance.csv`).

## Cara Menjalankan
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_eval.py
python simulate.py