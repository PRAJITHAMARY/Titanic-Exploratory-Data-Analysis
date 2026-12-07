
<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=25&pause=1200&color=00E5CC&center=true&vCenter=true&width=800&lines=TITANIC+SURVIVAL+PREDICTION;Machine+Learning+%7C+Exploratory+Data+Analysis;Predicting+Survival+Through+Data" alt="Animated Heading"/>

<br/>

### Machine Learning Web App & Exploratory Data Analysis

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

<br/>

<a href="https://titanic-web-app-production.up.railway.app/">
<img src="https://img.shields.io/badge/🚀_LIVE_DEMO-00E5CC?style=for-the-badge" />
</a>

<br/><br/>

**79.7% Test Accuracy | Decision Tree Classifier | Live Deployment**

</div>

---

## 📌 Project Overview

A responsive, production-ready Streamlit web application that predicts passenger survival aboard the RMS Titanic using a **Decision Tree Classifier** trained on historical passenger data.

This project combines Machine Learning with Exploratory Data Analysis (EDA) to investigate passenger survival patterns and deliver interactive survival predictions.

**Live App:** https://titanic-web-app-production.up.railway.app

---

## ✨ Key Features

- **Real-Time Survival Prediction:** Enter Passenger Class, Gender, Age and Ticket Fare to receive an instant survival prediction with probability percentage.
- **Decision Path Transparency:** Inspect the exact decision tree rules traversed for a passenger profile.
- **Input Validation:** Validates passenger class, gender, age (0–120) and ticket fare (£0–£1,000).
- **Model Analytics Dashboard:** Displays test accuracy, cross-validation metrics, confusion matrix heatmap and feature importance.
- **Historical Survival Insights:** Explore survival rates by passenger class and gender.
- **Responsive Interface:** Designed for desktop and mobile using a Black + Teal Dark Luxury theme.

## 🌐 Live Application

<div align="center">

### ⚓ Titanic Survival Predictor

<a href="https://titanic-web-app-production.up.railway.app/">
<img src="https://img.shields.io/badge/OPEN_LIVE_APPLICATION-00E5CC?style=for-the-badge&logo=railway&logoColor=black" />
</a>

<br/>

*Experience interactive Machine Learning predictions.*

</div>

---

## 🤖 Machine Learning Model Details

**Algorithm:** `DecisionTreeClassifier`

| Parameter | Configuration |
|---|---|
| Criterion | Gini |
| Maximum Depth | 4 |
| Random State | 42 |
| Training Split | 80% |
| Testing Split | 20% |

### Features Used

| Feature | Description |
|---|---|
| Pclass | Passenger ticket class (1, 2, 3) |
| Sex | Gender encoded as Male = 0, Female = 1 |
| Age | Passenger age in years |
| Fare | Ticket fare in GBP |

### Data Validation

- Complete records used: 714
- Training records: 571
- Testing records: 143
- Validation: Stratified 80/20 split

### Model Performance

<div align="center">

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **79.7%** |
| 5-Fold Cross-Validation Accuracy | **79.0%** |

</div>

---

## 📊 Exploratory Data Analysis

The repository also includes `Titanic_EDA.ipynb`, analyzing passenger survival patterns across gender, passenger class and age groups.

### Gender-Based Survival

| Gender | Survival Rate |
|---|---:|
| Female | 74.20% |
| Male | 18.89% |

### Passenger Class Analysis

| Passenger Class | Survival Rate |
|---|---:|
| 1st Class | 62.96% |
| 2nd Class | 47.28% |
| 3rd Class | 24.24% |

### Age Group Analysis

| Age Group | Survival Rate |
|---|---:|
| Children | 53.98% |
| Young Adults | 35.74% |
| Adults | 38.21% |
| Seniors | 26.92% |

### Key Findings

- Female passengers had significantly higher survival rates than male passengers.
- First-class passengers had higher survival rates than second- and third-class passengers.
- Children had the highest survival rate among the analyzed age groups.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Joblib | Model serialization |
| Railway | Cloud deployment |
| GitHub | Version control |

---

## 📁 Project Structure

```text
titanic-survival-prediction/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── train_model.py
├── model.joblib
├── model_metrics.json
├── titanic.csv
├── requirements.txt
│
├── Titanic_EDA.ipynb
├── project-1-guide.pdf
├── titanic.zip
│
├── .gitignore
└── README.md
```

---

## ⚙️ Local Setup & Running

**1. Clone the repository**

```bash
git clone https://github.com/PRAJITHAMARY/titanic-survival-prediction.git
```

**2. Navigate into the project**

```bash
cd titanic-survival-prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. (Optional) Retrain the model**

```bash
python train_model.py
```

This regenerates `model.joblib` and `model_metrics.json`.

**5. Launch the Streamlit application**

```bash
streamlit run app.py
```

---

## 🚀 Deployment

The application is deployed using Railway.

**Live Deployment:**  
https://titanic-web-app-production.up.railway.app

### Streamlit Community Cloud Deployment

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Click **New app**.
3. Select repository: `PRAJITHAMARY/titanic-survival-prediction`.
4. Select branch: `main`.
5. Set the main file path to `app.py`.
6. Click **Deploy**.

If `model.joblib` encounters a cross-version scikit-learn mismatch on cloud, `app.py` automatically rebuilds it from `titanic.csv`.

---

## 🎓 Learning Outcomes

- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Selection and Encoding
- Decision Tree Classification
- Model Training and Evaluation
- Stratified Train-Test Splitting
- Cross-Validation
- Model Explainability
- Streamlit Web Application Development
- Cloud Deployment

---

## 🔮 Future Improvements

- Compare Decision Tree with Random Forest and Logistic Regression.
- Improve prediction performance through hyperparameter tuning.
- Add more model evaluation visualizations.
- Enhance the interactive analytics dashboard.

---

<div align="center">

### ⚓ Turning Historical Data into Predictive Insights

**Built with Python | Machine Learning | Streamlit**

<br/>

⭐ If you find this project interesting, consider giving it a star!

</div>
