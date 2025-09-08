# Churn Prediction (scikit-learn)
Predict customer churn on the IBM Telco dataset. Includes preprocessing, training, evaluation, and model export.

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Download data (Kaggle CLI required)
kaggle datasets download -d blastchar/telco-customer-churn -p data
python - << 'PY'
import zipfile, glob
z = glob.glob('data/*.zip')[0]
with zipfile.ZipFile(z) as f: f.extractall('data')
PY

# Train
python src/train.py
