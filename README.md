# 🚗 Road Accident Severity Prediction System

A machine learning web application that predicts the severity of road accidents (fatal, major, or minor) based on road conditions, weather, time, and other contextual factors. Built with a Random Forest classifier and deployed via a Streamlit interface.

---

## 📁 Project Structure

```
├── indian_roads_dataset.csv   # Training dataset
├── model_training.py          # Model training script
├── app.py                     # Streamlit web application
├── model.pkl                  # Trained Random Forest model
├── label_encoder.pkl          # LabelEncoder for target variable
├── columns.pkl                # Feature columns used during training
└── README.md
```

---

## 🧠 Model Overview

| Property | Detail |
|---|---|
| Algorithm | Random Forest Classifier |
| Target variable | `accident_severity` (fatal / major / minor) |
| Training rows | ~20,000 |
| Test split | 30% stratified |
| Class balancing | SMOTE + `class_weight='balanced'` |

### Features Used

| Feature | Type | Description |
|---|---|---|
| `hour` | Numeric | Hour of the day (0–23) |
| `day_of_week` | Categorical | Day name (e.g. Monday) |
| `is_weekend` | Binary | 1 if Saturday or Sunday |
| `road_type` | Categorical | highway / rural / urban |
| `lanes` | Numeric | Number of lanes (1–6) |
| `traffic_signal` | Binary | 1 if traffic signal present |
| `weather` | Categorical | clear / fog / rain |
| `visibility` | Categorical | high / medium / low |
| `temperature` | Numeric | Temperature in °C |
| `traffic_density` | Categorical | low / medium / high |
| `cause` | Categorical | overspeeding / drunk driving / distraction / poor road / weather |
| `vehicles_involved` | Numeric | Number of vehicles involved |
| `is_peak_hour` | Binary | 1 if peak traffic hour |
| `festival` | Categorical | none / diwali / eid / holi / new year |
| `risk_score` | Numeric | Composite risk score (0.0–1.0) |
| `risk_score_sq` | Numeric | Engineered — squares risk_score to capture non-linear effects |
| `is_high_speed` | Binary | Engineered — 1 if risk_score > 0.7 |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/road-accident-severity.git
cd road-accident-severity
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python model_training.py
```
This generates `model.pkl`, `label_encoder.pkl`, and `columns.pkl`.

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
streamlit
```

Create a `requirements.txt` with the above, or install directly:
```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib streamlit
```

---

## 🔄 Training Pipeline

The training script follows this order — **sequence matters**:

```
Load CSV → Fill festival NaNs → Lowercase strings → Feature engineering
→ Label encode target → get_dummies → Train/test split (stratified)
→ SMOTE on train only → Fit RandomForest → Evaluate → Save artefacts
```

Key decisions in the pipeline:

**`festival` NaN filling** — the festival column is NaN for ~99% of rows (most days have no festival). Filling with `"none"` before `dropna()` preserves all 20,000 rows. Using plain `dropna()` without this step reduces the dataset to ~115 rows.

**Stratified split before SMOTE** — `stratify=y` ensures all three severity classes are proportionally represented in both train and test sets. SMOTE is then applied only to the training set to avoid synthetic samples leaking into evaluation.

**`class_weight='balanced'`** — acts as a second layer of defence against majority-class bias alongside SMOTE, penalising errors on fatal and major classes more heavily during tree building.

---

## 🖥️ Streamlit App

The app takes user inputs for all features and returns one of three predictions:

| Prediction | Display |
|---|---|
| `fatal` | 🚨 Fatal Accident |
| `major` | ⚠️ Major Severity Accident |
| `minor` | ✅ Minor Severity Accident |

> **Important:** All categorical inputs in the app must be lowercase and match the training data exactly (e.g. `"highway"` not `"Highway"`). The app computes `risk_score_sq` and `is_high_speed` automatically from the `risk_score` slider — these do not need separate inputs.

---

## ⚠️ Known Issues & Lessons Learned

During development, three bugs caused the model to always predict minor severity regardless of input:

1. **`dropna()` without handling sparse columns** — the `festival` column being 99.4% NaN reduced the training dataset from 20,000 rows to 115. Always check `df.isnull().sum()` before calling `dropna()`.

2. **SMOTE applied before train/test split** — caused data leakage where synthetic samples derived from test rows entered training. Always split first, then resample.

3. **Case mismatch between training and inference** — categorical values like `"Highway"` in the app didn't match `"highway"` from training, causing `pd.get_dummies` to generate columns that were silently zeroed out by `reindex`. Always lowercase string columns during training and use matching values in the UI.

---

## 📊 Model Performance

After fixes, evaluated on ~6,000 held-out test rows:

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| fatal | — | — | — |
| major | — | — | — |
| minor | — | — | — |

> Fill in the classification report values from your training run.

---

## 📄 License

MIT License. Free to use and modify.
