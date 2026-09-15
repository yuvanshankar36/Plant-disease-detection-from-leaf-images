# Plant Disease Detection and Treatment Recommendation System

This Python project trains a MobileNetV2 transfer-learning model on plant-leaf photos, predicts a disease from an uploaded image, gives treatment/prevention guidance, and saves each prediction in SQLite.

## 1. Setup

Use Python 3.10 or 3.11.

```powershell
cd "G:\My Drive\app\yuvan project\project2\PlantDiseaseDetection"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell prevents activation, run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.

## 2. Add the dataset

Download PlantVillage (or any folder-per-class leaf dataset) and arrange it like this:

```text
dataset/
  train/
    Tomato___Early_blight/
    Tomato___healthy/
    Potato___Late_blight/
  valid/                     # optional, but recommended
    Tomato___Early_blight/
    Tomato___healthy/
  test/                      # optional
    Tomato___Early_blight/
    Tomato___healthy/
```

Every class folder must have the same name in `train`, `valid`, and `test`. If `valid/` is omitted, the training script reserves 20% of `train/` for validation.

## 3. Train

```powershell
python training/train.py --epochs 12 --batch-size 32
```

The trained model and its label list are saved in `model/`. For improved accuracy, increase epochs to 20 or more. Training needs a machine with sufficient RAM; a GPU greatly speeds it up.

## 4. Run the web app

```powershell
streamlit run app/app.py
```

Open the local URL Streamlit displays. The application creates `database/disease.db` automatically.

## Project layout

- `training/train.py` — data loading, augmentation, MobileNetV2 training
- `prediction/predict.py` — validated image inference
- `database/database.py` — disease guidance and prediction history
- `app/app.py` — Streamlit interface

Treatment guidance is general educational information. Confirm pesticide selection, dosage, and local regulations with an agricultural extension officer before applying any product.
