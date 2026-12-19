# Medical Insurance Data Analysis & Statistical Exploration

## Overview

This project explores a medical insurance dataset to investigate the factors associated with variations in individual insurance charges.

Using Python and statistical analysis techniques, the project examines relationships between demographic characteristics, health indicators, smoking habits and medical insurance costs.

The analysis focuses on data cleaning, exploratory data analysis (EDA), feature engineering, statistical testing and data visualization.

## Objectives

- Understand the structure and characteristics of the insurance dataset.
- Explore the distribution of medical insurance charges.
- Investigate relationships between age, BMI, smoking habits and insurance costs.
- Identify patterns across demographic and categorical variables.
- Perform statistical hypothesis testing.
- Prepare a clean dataset for potential predictive modelling.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical hypothesis testing |
| Scikit-learn | Feature scaling |

## Dataset Description

The dataset contains individual medical insurance records.

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of dependents |
| smoker | Smoking status |
| region | Residential region |
| charges | Individual medical insurance charges |

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Examined dataset dimensions, data types and statistical summaries.
- Checked missing values and duplicate records.
- Visualized numerical distributions using histograms.
- Analyzed categorical variables using count plots.
- Identified potential outliers using boxplots.
- Examined numerical correlations using a heatmap.

### 2. Data Cleaning & Preprocessing

- Removed duplicate records.
- Converted categorical variables into numerical representations.
- Applied one-hot encoding to regional categories.
- Prepared categorical variables for statistical analysis.

### 3. Feature Engineering

Created BMI categories using predefined BMI ranges:

- Underweight
- Fit
- Overweight
- Obese

Applied one-hot encoding to the newly created BMI categories.

### 4. Statistical Analysis

**Pearson Correlation**

Used Pearson correlation coefficients to examine linear relationships between individual features and insurance charges.

**Chi-Square Test of Independence**

Applied Chi-square hypothesis testing to investigate associations between categorical features and quartile-based insurance charge categories.

Significance level: α = 0.05.

### 5. Feature Preparation

- Applied StandardScaler to selected numerical features.
- Examined statistical relationships to support feature exploration.
- Prepared a selected feature subset for potential future modelling.

## Visualizations

The project includes:

- Age distribution
- BMI distribution
- Insurance charge distribution
- Categorical variable distributions
- Numerical correlation heatmap
- Boxplots for numerical features

## Key Insights

This section will be updated with actual findings from the analysis.

Areas investigated include:

- Relationship between smoking status and insurance charges.
- Association between age and insurance costs.
- Relationship between BMI and insurance charges.
- Differences in insurance costs across demographic categories.

## Project Structure

```text
medical-insurance-data-analysis/
│
├── data/
│   └── insurance.csv
│
├── notebooks/
│   └── insurance_analysis.ipynb
│
├── images/
│   ├── age_distribution.png
│   ├── bmi_distribution.png
│   ├── charges_distribution.png
│   └── correlation_heatmap.png
│
├── README.md
└── requirements.txt
```

## Installation & Usage

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook using Jupyter or VS Code.

## Future Improvements

- Perform deeper statistical analysis.
- Explore feature interactions.
- Investigate additional statistical relationships.
- Develop predictive machine learning models.
- Evaluate model performance using appropriate metrics.

## Author

Python Data Analysis Project.
