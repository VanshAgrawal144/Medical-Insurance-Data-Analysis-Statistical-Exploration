
#%%
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('insurance.csv')


# ================== EDA =======================

#%%
print(df.info())
print(df.describe())
print(df.isnull().sum())


#%%
numeric_columns = ['age', 'bmi', 'charges']


#%%
for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=20)
    plt.title(f'Distribution of {col}')
    plt.show()


#%%
sns.countplot(x=df['children'])
plt.show()

sns.countplot(x=df['smoker'])
plt.show()

sns.countplot(x=df['sex'])
plt.show()


#%%
for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()


#%%
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title('Correlation Heatmap')
plt.show()


# ======== DATA CLEANING AND PREPROCESSING ============

#%%
df_cleaned = df.copy()


#%%
print(df_cleaned.shape)

df_cleaned.drop_duplicates(inplace=True)

print(df_cleaned.shape)
print(df_cleaned.isnull().sum())
print(df_cleaned.dtypes)


#%%
print(df_cleaned['sex'].value_counts())


#%%
# Converting categorical data into numerical data

df_cleaned['sex'] = df_cleaned['sex'].map({
    'male': 0,
    'female': 1
})

df_cleaned['smoker'] = df_cleaned['smoker'].map({
    'yes': 1,
    'no': 0
})

df_cleaned.rename(columns={
    'sex': 'is_female',
    'smoker': 'is_smoker'
}, inplace=True)

df_cleaned.head()


#%%
# One-hot encoding region

df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['region'],
    drop_first=True,
    dtype=int
)

df_cleaned.head()


# ============== FEATURE ENGINEERING AND EXTRACTION =============================

#%%
sns.histplot(df['bmi'], kde=True)
plt.title('BMI Distribution')
plt.show()


#%%
# Creating BMI categories

df_cleaned['bmi_categories'] = pd.cut(
    df_cleaned['bmi'],
    bins=[0, 18.5, 24.9, 29.9, float('inf')],
    labels=['Underweight', 'Fit', 'Overweight', 'Obese']
)


#%%
# One-hot encoding BMI categories

df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['bmi_categories'],
    drop_first=False,
    dtype=int
)

df_cleaned.head()


# ============== FEATURE SCALING =============================

#%%
from sklearn.preprocessing import StandardScaler

cols = ['age', 'bmi', 'children']

scaler = StandardScaler()

df_cleaned[cols] = scaler.fit_transform(df_cleaned[cols])


#%%
df_cleaned.head()


# ============== PEARSON CORRELATION =============================

#%%
from scipy.stats import pearsonr

selected_features = [
    'age',
    'is_female',
    'bmi',
    'children',
    'is_smoker',
    'region_northwest',
    'region_southeast',
    'region_southwest',
    'bmi_categories_Underweight',
    'bmi_categories_Fit',
    'bmi_categories_Overweight',
    'bmi_categories_Obese'
]


correlations = {
    feature: pearsonr(
        df_cleaned[feature],
        df_cleaned['charges']
    )[0]
    for feature in selected_features
}


correlation_df = pd.DataFrame(
    list(correlations.items()),
    columns=['Feature', 'Pearson Correlation']
)

correlation_df = correlation_df.sort_values(
    by='Pearson Correlation',
    ascending=False
)

print(correlation_df)


# ============== CHI-SQUARE TEST =============================

#%%
cat_features = [
    'is_female',
    'is_smoker',
    'region_northwest',
    'region_southeast',
    'region_southwest',
    'bmi_categories_Fit',
    'bmi_categories_Overweight',
    'bmi_categories_Obese'
]


#%%
from scipy.stats import chi2_contingency

alpha = 0.05

df_cleaned['charges_bin'] = pd.qcut(
    df_cleaned['charges'],
    q=4,
    labels=False
)

chi2_results = {}


for col in cat_features:

    contingency = pd.crosstab(
        df_cleaned[col],
        df_cleaned['charges_bin']
    )

    chi2_stat, p_val, _, _ = chi2_contingency(contingency)

    decision = (
        'Reject Null (Association Found)'
        if p_val < alpha
        else 'Fail to Reject Null (Insufficient Evidence)'
    )

    chi2_results[col] = {
        'chi2_statistic': chi2_stat,
        'p_value': p_val,
        'Decision': decision
    }


chi2_df = pd.DataFrame(chi2_results).T

chi2_df = chi2_df.sort_values(
    by='p_value'
)

print(chi2_df)


# ============== FINAL FEATURE SELECTION =============================

#%%
final_df = df_cleaned[
    [
        'age',
        'is_female',
        'bmi',
        'children',
        'is_smoker',
        'charges',
        'region_southeast',
        'bmi_categories_Obese'
    ]
]

final_df.head()
# %%
