# Titanic Survival Prediction – Machine Learning Web App

A responsive, production-ready Streamlit web application that predicts passenger survival aboard the RMS Titanic using a **Decision Tree Classifier** trained on historical passenger data.

---

## Key Features

- **Real-Time Survival Prediction**: Enter **Passenger Class** (1st, 2nd, 3rd), **Gender**, **Age**, and **Ticket Fare** to get an instant prediction (**Survived** or **Not Survived**) along with the exact survival probability percentage.
- **Decision Path Transparency**: Inspect the exact decision tree rules traversed for any passenger profile.
- **Input Validation & Error Handling**: Validates passenger class, gender, age range (`0–120`), and ticket fare range (`£0–£1,000`) with clear error feedback.
- **Model Explanation & Analytics Dashboard**: Displays **79.7%** test accuracy, 5-fold cross-validation metrics, confusion matrix heatmap, feature importance breakdown, and historical survival rates by class and gender.
- **Responsive Design**: Styled in a Black & Teal Dark Luxury palette (`#000000`, `#111111`, `#1A1A1A`, `#00E5CC`, `#00B8D9`) for both desktop and mobile viewports.

---

## Project Structure

```text
Titanic Survival Prediction Web App/
├── .streamlit/
│   └── config.toml        # Black & Teal Dark Luxury Streamlit theme configuration
├── app.py                 # Main Streamlit web application
├── train_model.py         # Dataset preprocessing, Decision Tree training & evaluation
├── model.joblib           # Pre-trained scikit-learn DecisionTreeClassifier
├── model_metrics.json     # Persisted evaluation metrics & feature importances
├── titanic.csv            # Titanic passenger dataset (891 rows; 714 complete feature rows)
├── requirements.txt       # Python dependencies for local & Streamlit Cloud deployment
└── README.md              # Project documentation
```

---

## Machine Learning Model Details

- **Algorithm**: `DecisionTreeClassifier` (`criterion="gini"`, `max_depth=4`, `random_state=42`)
- **Features**:
  - `Pclass` — Ticket class (`1`, `2`, `3`)
  - `Sex` — Gender encoded as `Male = 0`, `Female = 1`
  - `Age` — Passenger age in years (`float`)
  - `Fare` — Ticket fare in GBP (`float`)
- **Validation Split**: Stratified 80% training (571 rows) / 20% testing (143 rows) on complete records (`714` total)
- **Performance**:
  - **Test Accuracy**: **79.7%**
  - **5-Fold Cross-Validation Accuracy**: **79.0%**

---

## Local Setup & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Re-train the model**:
   ```bash
   python train_model.py
   ```
   This regenerates `model.joblib` and `model_metrics.json`.

3. **Launch the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, `train_model.py`, `model.joblib`, `model_metrics.json`, `titanic.csv`, `requirements.txt`, and `.streamlit/config.toml`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. If `model.joblib` encounters a cross-version scikit-learn mismatch on cloud, `app.py` automatically rebuilds it cleanly from `titanic.csv`.
