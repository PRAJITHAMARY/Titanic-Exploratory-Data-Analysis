<!-- ================================================= -->
<!--              TITANIC EDA PROJECT                 -->
<!-- ================================================= -->

<h1 align="center">🚢 TITANIC EXPLORATORY DATA ANALYSIS</h1>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Georgia&weight=700&size=25&duration=3000&pause=1000&color=D4AF37&center=true&vCenter=true&width=800&lines=Exploring+the+Titanic+Dataset;Uncovering+Survival+Patterns;Turning+Data+Into+Insights" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PYTHON-102A43?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PANDAS-D4AF37?style=for-the-badge&logo=pandas&logoColor=102A43"/>
  <img src="https://img.shields.io/badge/NUMPY-4682B4?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/MATPLOTLIB-A7C7E7?style=for-the-badge&logoColor=102A43"/>
  <img src="https://img.shields.io/badge/SEABORN-102A43?style=for-the-badge&logoColor=white"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PROJECT-COMPLETED-D4AF37?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/DATA%20SCIENCE-EDA-4682B4?style=for-the-badge"/>
</p>

<p align="center">
  <b>Discovering the hidden patterns behind one of history's most famous maritime disasters.</b>
</p>

---

## 📌 01. PROJECT OVERVIEW

The **Titanic Exploratory Data Analysis (EDA)** project focuses on analyzing passenger data from the RMS Titanic disaster to discover patterns and factors associated with passenger survival.

Using Python and its powerful data analysis libraries, this project explores how gender, passenger class, and age were associated with survival outcomes.

The objective is to transform raw passenger information into meaningful insights through data cleaning, statistical analysis, grouping, aggregation, and visualization.

---

## 🎯 02. PROJECT OBJECTIVES

- Understand the structure and characteristics of the Titanic dataset.
- Identify and handle missing values.
- Perform data cleaning and preprocessing.
- Analyze survival rates based on gender.
- Investigate the relationship between passenger class and survival.
- Explore survival patterns across different age groups.
- Create informative and visually appealing charts.
- Extract meaningful conclusions from the analysis.

---

## 🛠️ 03. TECHNOLOGIES & TOOLS

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Google Colab | Development environment |
| GitHub | Project hosting and version control |

---

## 📂 04. DATASET INFORMATION

**Dataset:** Titanic Dataset – Kaggle

**Source:** [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data)

| Dataset Details | Value |
|---|---:|
| Total Records | 891 |
| Initial Features | 12 |
| Target Variable | Survived |
| Missing Value Columns | 3 |
| Duplicate Records | 0 |

### Dataset Features

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identifier |
| Survived | Survival status (0 = No, 1 = Yes) |
| Pclass | Passenger ticket class |
| Name | Passenger name |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Ticket | Ticket number |
| Fare | Passenger fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation |

---

## 🔄 05. PROJECT WORKFLOW

```text
          DATA COLLECTION
                 |
                 ▼
           DATA LOADING
                 |
                 ▼
          DATA INSPECTION
                 |
                 ▼
       MISSING VALUE ANALYSIS
                 |
                 ▼
           DATA CLEANING
                 |
                 ▼
      EXPLORATORY DATA ANALYSIS
                 |
                 ▼
       GROUPING & AGGREGATION
                 |
                 ▼
         SURVIVAL ANALYSIS
                 |
                 ▼
         DATA VISUALIZATION
                 |
                 ▼
          FINAL INSIGHTS
```

## 🔍 06. EXPLORATORY DATA ANALYSIS

The Titanic dataset was explored using Pandas to understand its structure, identify data quality issues, and discover meaningful patterns.

| Function | Purpose |
|:---|:---|
| `head()` | Displayed the first few records |
| `info()` | Examined column names, data types, and non-null counts |
| `describe()` | Generated descriptive statistical summaries |
| `isnull().sum()` | Identified missing values |
| `duplicated().sum()` | Checked duplicate records |
| `groupby()` | Compared survival rates across passenger categories |
| `value_counts()` | Examined categorical distributions |

---

## 🧹 07. DATA CLEANING & PREPROCESSING

Missing values were identified and handled using appropriate preprocessing techniques.

### Missing Value Treatment

| Column | Missing Values | Treatment |
|:---|---:|:---|
| Age | 177 | Median imputation grouped by Pclass and Sex |
| Cabin | 687 | Dropped due to high missing percentage |
| Embarked | 2 | Filled using mode |

### Cleaning Summary

| Metric | Result |
|:---|---:|
| Initial Rows | 891 |
| Initial Columns | 12 |
| Duplicate Records | 0 |
| Remaining Missing Values | 0 |
| Final Rows | 891 |
| Final Columns | 11 |

> **Result:** The dataset was successfully cleaned and prepared for further analysis.

---

## 📊 08. KEY ANALYSIS & FINDINGS

### 8.1 Survival Rate by Gender

The analysis compared survival rates between female and male passengers.

| Gender | Survival Rate |
|:---|---:|
| ♀ Female | **74.20%** |
| ♂ Male | **18.89%** |

**Key Finding:** Female passengers had a considerably higher survival rate than male passengers.

### 8.2 Survival Rate by Passenger Class

The analysis investigated whether ticket class was associated with survival.

| Passenger Class | Survival Rate |
|:---|---:|
| 🥇 First Class | **62.96%** |
| 🥈 Second Class | **47.28%** |
| 🥉 Third Class | **24.24%** |

**Key Finding:** First-class passengers had the highest survival rate, while third-class passengers had the lowest.

### 8.3 Survival Rate by Age Group

Passengers were categorized into four age groups to understand survival patterns.

| Age Group | Survival Rate |
|:---|---:|
| Children | **53.98%** |
| Young Adults | **35.74%** |
| Adults | **38.21%** |
| Seniors | **26.92%** |

**Key Finding:** Children had a comparatively higher survival rate, whereas senior passengers had the lowest survival rate.

---

## 📈 09. DATA VISUALIZATION

The project uses Matplotlib and Seaborn to present the analysis through clear and informative charts.

### Visualization Gallery

| Analysis | Visualization |
|:---|:---|
| Gender Analysis | Female vs Male Survival Rate |
| Passenger Class Analysis | Survival Rate by Pclass |
| Age Analysis | Survival Rate by Age Group |

### Project Color Palette

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Ocean-%23102A43-102A43?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Vintage%20Gold-%23D4AF37-D4AF37?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Ocean%20Blue-%234682B4-4682B4?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Iceberg%20Blue-%23A7C7E7-A7C7E7?style=for-the-badge" />
</p>

| Color | Hex Code | Usage |
|:---|:---|:---|
| Deep Ocean | `#102A43` | Primary background and text |
| Vintage Gold | `#D4AF37` | Highlights and accents |
| Ocean Blue | `#4682B4` | Chart elements |
| Iceberg Blue | `#A7C7E7` | Secondary chart elements |

The same palette is used throughout the project to maintain a consistent Titanic-inspired visual identity.

---

## 💡 10. KEY INSIGHTS

1. Female passengers had a much higher survival rate than male passengers.
2. First-class passengers had better survival outcomes than second- and third-class passengers.
3. Children had comparatively higher survival rates.
4. Senior passengers had the lowest survival rate among the analyzed age groups.
5. Gender, passenger class, and age group showed meaningful associations with survival.

---

## 🏁 11. FINAL CONCLUSION

The Titanic Exploratory Data Analysis project reveals meaningful patterns in passenger survival.

The analysis indicates that gender, passenger class, and age group were associated with survival outcomes.

Female passengers and first-class passengers had substantially higher survival rates. Children also showed comparatively better survival outcomes, while senior passengers had the lowest survival rate among the analyzed age groups.

### Skills Demonstrated

- Data inspection and preprocessing
- Missing value treatment
- Exploratory Data Analysis
- Statistical grouping and aggregation
- Data visualization
- Extracting insights from real-world datasets

**Overall, this project demonstrates how exploratory data analysis can transform raw data into meaningful information.**

*Note: These findings describe associations in the dataset and do not establish causation.*

---

## 📁 12. REPOSITORY STRUCTURE

```text
Titanic-Exploratory-Data-Analysis/
│
├── Titanic_EDA.ipynb
├── README.md
│
└── dataset/
    └── train.csv
