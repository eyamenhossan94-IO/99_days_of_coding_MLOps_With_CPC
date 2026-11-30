# Day-019: Exploratory Data Analysis (EDA) — TikTok Scraper Dataset

## 📌 Project Overview

This project focuses on performing **Exploratory Data Analysis (EDA)** on a TikTok Scraper Dataset containing 1,200 records and 52 columns.

The primary objective is to understand TikTok video engagement patterns, analyze relationships between numerical features, explore categorical distributions, identify outliers, and detect data quality issues before applying machine learning techniques.

The analysis was performed using Python in Google Colab with Pandas, Matplotlib, and Seaborn.

## 📂 Dataset Information

| Attribute | Details |
|---|---|
| Dataset | TikTok Scraper Dataset |
| Total Records | 1,200 |
| Total Columns | 52 |
| Data Type | Numerical & Categorical |
| Platform | TikTok |
| Environment | Google Colab |

## 🛠️ Technologies & Libraries

- **Python** — Programming language
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical operations
- **Matplotlib** — Data visualization
- **Seaborn** — Statistical visualization
- **Google Colab** — Development environment

## 🔍 Exploratory Data Analysis

The following analysis techniques were performed:

1. Dataset inspection using `head()`, `tail()`, `shape`, and `info()`.
2. Statistical summary using `describe()`.
3. Missing value analysis.
4. Duplicate value detection.
5. Numerical feature distribution analysis.
6. Histograms for understanding data distributions.
7. Categorical feature analysis using count plots.
8. Correlation analysis using a heatmap.
9. Identification of outliers and data quality issues.

## 📊 Three Key Findings

### 1. Strong Positive Correlation Among Engagement Metrics

The correlation heatmap revealed strong positive relationships among TikTok engagement metrics.

| Feature Relationship | Correlation |
|---|---:|
| `playCount` & `diggCount` | 0.88 |
| `diggCount` & `commentCount` | 0.82 |
| `diggCount` & `shareCount` | 0.78 |

In contrast, `authorMeta/fans` has relatively weak correlations with video-level engagement metrics (0.15–0.21).

**Insight:** Video engagement metrics are more strongly associated with one another than with creator follower counts in this dataset.

### 2. Severe Right-Skewness Across Numeric Distributions

The histograms showed heavily right-skewed distributions across:

- `playCount`
- `diggCount`
- `commentCount`
- `shareCount`
- `videoMeta/duration`

Most videos received relatively low engagement, while a small number of viral videos achieved exceptionally high engagement.

**Extreme values identified:**
- Maximum plays: 354.8 million
- Maximum likes: 37.2 million
- Maximum video duration: 356 seconds

**Insight:** TikTok engagement follows a highly uneven distribution, with a small number of videos accounting for exceptionally high engagement.

### 3. Dominance of Unverified Creators & Non-Original Audio

Categorical count plots revealed that:

- Most creators in the dataset are unverified (`authorMeta/verified = False`).
- A large proportion of videos use reused or secondary audio (`musicMeta/musicOriginal = False`).
- Unverified creators using non-original audio represent the largest segment.

**Insight:** The dataset contains substantial representation of unverified creators and videos using non-original audio.

## ⚠️ Data Quality Issues

### 1. High Missing Value Percentage

Several nested metadata columns contain a very high percentage of missing values.

Examples:

| Column | Missing Values |
|---|---:|
| `mentions/1` – `mentions/5` | 1,155–1,199 |
| `effectStickers/*` | 1,120–1,195 |

These columns contain more than 93% missing values in several cases.

### 2. Zero-Value Anomalies

Some records contain zero values in physical video metadata:

- `videoMeta/duration = 0`
- `videoMeta/height = 0`
- `videoMeta/width = 0`

These values require further investigation before using the columns for statistical analysis or machine learning.

### 3. Inconsistent Data Types

The `searchHashtag/views` column contains formatted string values such as:

- `"556B"`
- `"17.2B"`

These values need to be converted into a consistent numerical representation before quantitative analysis.

## 🧹 Data Cleaning

The following cleaning approaches were used or identified as necessary:

- Removed unnecessary quotation marks from column names and string values.
- Converted relevant columns into numeric types.
- Used `pd.to_numeric()` with `errors='coerce'` to handle invalid numeric values.
- Identified highly sparse columns.
- Investigated zero-value anomalies.
- Evaluated missing values before further analysis.

Example:

```python
df.columns = df.columns.str.replace('"', '', regex=False)

df = df.apply(
    lambda col: col.str.replace('"', '', regex=False)
    if col.dtype == 'object'
    else col
)

df['playCount'] = pd.to_numeric(
    df['playCount'],
    errors='coerce'
)
```

## 📈 Key Learnings

Through this EDA project, I learned:

- How to inspect and understand a real-world dataset.
- How to identify missing values and inconsistent data types.
- How to visualize numerical and categorical features.
- How to interpret correlation heatmaps.
- How to recognize right-skewed distributions and extreme outliers.
- Why data cleaning is essential before machine learning.
- How social media engagement metrics relate to one another.

## 📁 Project Structure

```text
Day-019-EDA-TikTok-Dataset/
│
├── dataset/
│   └── tiktok_dataset.xlsx
│
├── notebook/
│   └── Day_019_EDA.ipynb
│
├── images/
│   ├── correlation_heatmap.png
│   ├── numerical_histograms.png
│   └── categorical_countplots.png
│
└── README.md
```

## 🚀 Conclusion

This project provided practical experience in analyzing real-world social media data through Exploratory Data Analysis.

The findings demonstrate strong relationships among video engagement metrics, highly skewed engagement distributions, and significant data quality challenges.

This analysis establishes a foundation for future data preprocessing, feature engineering, statistical analysis, and machine learning applications.

---

**Day-019 | Data Science & Machine Learning Journey**

*Learning, Exploring, and Building with Data.*
