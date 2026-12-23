# Paisabazaar Credit Score Classification
# Keep dataset-2.csv in the same folder as this file.

# Project Name    - Paisabazaar Credit Score Classification

# Project Type    - EDA and Multi-class Classification | Contribution    - Individual | Team Member 1 - Aniket Dayal

# Project Summary -

# GitHub Link -

# Problem Statement

# General Guidelines : -

# Chart visualization code

# Let's Begin !

# 1. Know Your Data

# Import Libraries

# %%
try:
    from IPython.display import display
except ImportError:
    display = print
# Import libraries for data handling, plotting, statistics and modelling
import warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, RandomizedSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, ConfusionMatrixDisplay)
warnings.filterwarnings("ignore")
set_config(display="text")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
ORDER = ["Poor", "Standard", "Good"]
PALETTE = {"Poor": "#d9534f", "Standard": "#f0ad4e", "Good": "#5cb85c"}

# Dataset Loading

# %%
def load_data(path="dataset-2.csv"):
    """Load the CSV and fail with a clear message if it is missing or empty."""
    try:
        data = pd.read_csv(path)
    except FileNotFoundError as err:
        raise FileNotFoundError(f"'{path}' not found. Keep it in the same folder as this notebook.") from err
    if data.empty:
        raise ValueError("The dataset has no rows.")
    return data

df = load_data()

# Dataset First View

# %%
# First and last five rows
display(df.head())
display(df.tail())

# Dataset Rows & Columns count

# %%
print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

# Dataset Information

# %%
df.info()

# Duplicate Values

# %%
print("Duplicate rows:", df.duplicated().sum())
print("Unique customers:", df["Customer_ID"].nunique(), "| Records per customer:", df.groupby("Customer_ID").size().unique())

# Missing Values/Null Values

# %%
missing = df.isnull().sum()
print("Total missing values:", missing.sum())
# Text placeholders that act as hidden missing values
for col in ["Type_of_Loan", "Payment_of_Min_Amount"]:
    print(col, "->", df[col].isin(["No Data", "Not Specified", "NM"]).sum(), "placeholder values")

# %%
plt.figure(figsize=(14, 4))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing value map (a single flat colour means no nulls)")
plt.show()

# What did you know about your dataset?

# 2. Understanding Your Variables

# %%
print(df.columns.tolist())

# %%
display(df.describe().T.round(2))

# Variables Description

# Check Unique Values for each variable.

# %%
display(df.nunique().to_frame("unique_values"))

# 3. Data Wrangling

# Data Wrangling Code

# %%
LOAN_TYPES = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
              "Mortgage Loan", "Payday Loan", "Personal Loan", "Student Loan"]

def wrangle(data):
    """Return an analysis-ready copy: drop personal identifiers and expand the loan list."""
    out = data.drop(columns=["ID", "Name", "SSN"], errors="ignore").copy()
    for loan in LOAN_TYPES:
        out["Has_" + loan.replace(" ", "_").replace("-", "_")] = out["Type_of_Loan"].str.contains(loan, regex=False).astype(int)
    out["Payment_of_Min_Amount"] = out["Payment_of_Min_Amount"].replace("NM", "Not_Mentioned")
    return out.drop(columns="Type_of_Loan")

data = wrangle(df)
# One row per customer (median of numbers, most frequent label) for independent statistical tests
customers = data.groupby("Customer_ID").agg(
    Outstanding_Debt=("Outstanding_Debt", "median"),
    Credit_Mix=("Credit_Mix", "first"),
    Occupation=("Occupation", "first"),
    Credit_Score=("Credit_Score", lambda s: s.mode().iloc[0]))
print(data.shape, customers.shape)

# What all manipulations have you done and insights you found?

# 4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables

# Chart - 1

# %%
def count_plot(col, title):
    """Count plot with percentage labels."""
    ax = sns.countplot(data=data, x=col, order=ORDER, palette=PALETTE)
    for c in ax.containers:
        ax.bar_label(c, fmt=lambda v: f"{v/len(data):.1%}")
    ax.set_title(title)
    plt.show()

count_plot("Credit_Score", "Distribution of credit score")

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 2

# %%
data["Credit_Mix"].value_counts().plot.pie(autopct="%1.1f%%", figsize=(5, 5), ylabel="")
plt.title("Share of credit mix")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 3

# %%
sns.histplot(data=data, x="Annual_Income", bins=40, kde=True)
plt.title("Annual income distribution")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 4

# %%
sns.histplot(data=data, x="Outstanding_Debt", bins=40, kde=True)
plt.title("Outstanding debt distribution")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 5

# %%
sns.boxplot(data=data, x="Credit_Score", y="Outstanding_Debt", order=ORDER, palette=PALETTE, showfliers=False)
plt.title("Outstanding debt by credit score")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 6

# %%
sns.violinplot(data=data, x="Credit_Score", y="Interest_Rate", order=ORDER, palette=PALETTE, cut=0)
plt.title("Interest rate by credit score")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 7

# %%
sns.boxplot(data=data, x="Credit_Score", y="Delay_from_due_date", order=ORDER, palette=PALETTE, showfliers=False)
plt.title("Days of delay by credit score")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 8

# %%
sns.kdeplot(data=data, x="Credit_History_Age", hue="Credit_Score", hue_order=ORDER, palette=PALETTE, common_norm=False, fill=True)
plt.title("Credit history length (months) by credit score")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 9

# %%
table = pd.crosstab(data["Credit_Mix"], data["Credit_Score"], normalize="index")[ORDER] * 100
table.plot.bar(stacked=True, color=[PALETTE[c] for c in ORDER], figsize=(9, 4))
plt.title("Credit score within each credit mix")
plt.ylabel("% of records")
plt.legend(bbox_to_anchor=(1, 1))
plt.show()
display(table.round(1))

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 10

# %%
table = pd.crosstab(data["Payment_of_Min_Amount"], data["Credit_Score"], normalize="index")[ORDER] * 100
table.plot.bar(stacked=True, color=[PALETTE[c] for c in ORDER], figsize=(9, 4))
plt.title("Credit score by minimum-amount payment")
plt.ylabel("% of records")
plt.legend(bbox_to_anchor=(1, 1))
plt.show()
display(table.round(1))

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 11

# %%
table = pd.crosstab(data["Num_of_Loan"], data["Credit_Score"], normalize="index")[ORDER] * 100
table.plot.bar(stacked=True, color=[PALETTE[c] for c in ORDER], figsize=(9, 4))
plt.title("Credit score by number of loans")
plt.ylabel("% of records")
plt.legend(bbox_to_anchor=(1, 1))
plt.show()
display(table.round(1))

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 12

# %%
monthly = pd.crosstab(data["Month"], data["Credit_Score"], normalize="index")[ORDER] * 100
monthly.plot(marker="o", color=[PALETTE[c] for c in ORDER], figsize=(9, 4))
plt.title("Credit score mix by month")
plt.ylabel("% of records")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 13

# %%
sample = data.sample(3000, random_state=RANDOM_STATE)
sns.scatterplot(data=sample, x="Annual_Income", y="Monthly_Balance", hue="Credit_Score", hue_order=ORDER, palette=PALETTE, s=14)
plt.title("Income vs monthly balance, coloured by score (3,000 records)")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 3. Will the gained insights help creating a positive business impact?

# Chart - 14 - Correlation Heatmap

# %%
num = data.select_dtypes("number").drop(columns=["Customer_ID"]).loc[:, lambda d: ~d.columns.str.startswith("Has_")]
plt.figure(figsize=(14, 10))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Correlation heatmap")
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# Chart - 15 - Pair Plot

# %%
pair_cols = ["Outstanding_Debt", "Interest_Rate", "Delay_from_due_date", "Credit_History_Age", "Credit_Score"]
sns.pairplot(data[pair_cols].sample(1500, random_state=RANDOM_STATE), hue="Credit_Score", hue_order=ORDER, palette=PALETTE, plot_kws={"s": 10})
plt.show()

# 1. Why did you pick the specific chart?

# 2. What is/are the insight(s) found from the chart?

# 5. Hypothesis Testing

# Based on your chart experiments, define three hypothetical statements from the dataset. In the next three questions, perform hypothesis testing to obtain final conclusion about the statements through your code and statistical testing.

# Hypothetical Statement - 1

# 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

# 2. Perform an appropriate statistical test.

# %%
def conclude(p, alpha=0.05):
    """Print the decision for a p-value."""
    print(f"p-value = {p:.4g} ->", "Reject H0" if p < alpha else "Fail to reject H0")

poor = customers.loc[customers.Credit_Score == "Poor", "Outstanding_Debt"]
good = customers.loc[customers.Credit_Score == "Good", "Outstanding_Debt"]
u, p = stats.mannwhitneyu(poor, good, alternative="greater")
print(f"U = {u:.0f}; medians: Poor {poor.median():.0f}, Good {good.median():.0f}")
conclude(p)

# Which statistical test have you done to obtain P-Value?

# Why did you choose the specific statistical test?

# Hypothetical Statement - 2

# 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

# 2. Perform an appropriate statistical test.

# %%
table = pd.crosstab(customers["Credit_Mix"], customers["Credit_Score"])
chi2, p, dof, _ = stats.chi2_contingency(table)
cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
print(f"chi2 = {chi2:.1f}, dof = {dof}, Cramer's V = {cramers_v:.3f}")
conclude(p)

# Which statistical test have you done to obtain P-Value?

# Why did you choose the specific statistical test?

# Hypothetical Statement - 3

# 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

# 2. Perform an appropriate statistical test.

# %%
table = pd.crosstab(customers["Occupation"], customers["Credit_Score"])
chi2, p, dof, _ = stats.chi2_contingency(table)
cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
print(f"chi2 = {chi2:.1f}, dof = {dof}, Cramer's V = {cramers_v:.3f}")
conclude(p)

# Which statistical test have you done to obtain P-Value?

# Why did you choose the specific statistical test?

# 6. Feature Engineering & Data Pre-processing

# 1. Handling Missing Values

# %%
# No nulls exist. Placeholders are kept as their own category because "not reported" can carry information.
assert data.isnull().sum().sum() == 0, "Unexpected missing values"
print("No imputation required")

# What all missing value imputation techniques have you used and why did you use those techniques?

# 2. Handling Outliers

# %%
class QuantileClipper(BaseEstimator, TransformerMixin):
    """Cap numeric values at percentiles learned from training data only (prevents leakage)."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)

demo = data[["Total_EMI_per_month"]]
print("EMI max before:", demo.max().iloc[0].round(1), "| after:", QuantileClipper().fit_transform(demo).max().iloc[0].round(1))

# What all outlier treatment techniques have you used and why did you use those techniques?

# 3. Categorical Encoding

# %%
# Credit_Mix has a natural order; the other text columns do not
ORDINAL = ["Credit_Mix"]
NOMINAL = ["Occupation", "Payment_of_Min_Amount", "Payment_Behaviour"]
print(OrdinalEncoder(categories=[["Bad", "Standard", "Good"]]).fit_transform(data[ORDINAL])[:5].ravel())
print(pd.get_dummies(data[NOMINAL]).shape)

# What all categorical encoding techniques have you used & why did you use those techniques?

# 4. Textual Data Preprocessing

# 1. Expand Contraction

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 2. Lower Casing

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 3. Removing Punctuations

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 4. Removing URLs & Removing words and digits contain digits.

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 5. Removing Stopwords & Removing White spaces

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 6. Rephrase Text

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 7. Tokenization

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 8. Text Normalization

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# Which text normalization technique have you used and why?

# 9. Part of speech tagging

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# 10. Text Vectorization

# %%
# Not applicable: this is a tabular dataset with no free-text feature.

# Which text vectorization technique have you used and why?

# 4. Feature Manipulation & Selection

# 1. Feature Manipulation

# %%
def add_features(frame):
    """Create ratio features that describe affordability."""
    out = frame.copy()
    income = out["Annual_Income"].clip(lower=1)
    out["Debt_to_Income"] = out["Outstanding_Debt"] / income
    out["EMI_to_Salary"] = out["Total_EMI_per_month"] / out["Monthly_Inhand_Salary"].clip(lower=1)
    # Monthly salary is 0.998 correlated with annual income, so keep only one
    return out.drop(columns="Monthly_Inhand_Salary")

data = add_features(data)
y = data["Credit_Score"]
groups = data["Customer_ID"]
X = data.drop(columns=["Credit_Score", "Customer_ID"])
print(X.shape)

# 2. Feature Selection

# %%
# Rank features by mutual information on a sample of TRAINING customers only
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups))
pick = np.random.RandomState(RANDOM_STATE).choice(train_idx, 8000, replace=False)
encoded = X.iloc[pick].apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else pd.factorize(s)[0])
mi = pd.Series(mutual_info_classif(encoded, y.iloc[pick], random_state=RANDOM_STATE), index=X.columns).sort_values()
mi.plot.barh(figsize=(8, 8), title="Mutual information with Credit_Score")
plt.show()

# Drop the loan flags: the loan count already captures most of their signal
selected = [c for c in X.columns if not c.startswith("Has_")]
X = X[selected]
print(len(selected), "features kept:", selected)

# What all feature selection methods have you used  and why?

# Which all features you found important and why?

# 5. Data Transformation

# Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?

# %%
SKEWED = ["Annual_Income", "Outstanding_Debt", "Total_EMI_per_month", "Amount_invested_monthly",
          "Monthly_Balance", "Debt_to_Income", "EMI_to_Salary"]
print(pd.DataFrame({"before": X[SKEWED].skew(), "after_log1p": np.log1p(X[SKEWED]).skew()}).round(2))

# 6. Data Scaling

# %%
NUMERIC = [c for c in X.columns if c not in ORDINAL + NOMINAL]

def make_preprocessor(linear=False):
    """Build the preprocessing step; linear models also get log transform and scaling."""
    encoders = [("ord", OrdinalEncoder(categories=[["Bad", "Standard", "Good"]]), ORDINAL),
                ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL)]
    if not linear:
        return ColumnTransformer([("num", QuantileClipper(), NUMERIC)] + encoders)
    def numeric_steps(log):
        steps = [("clip", QuantileClipper())]
        if log:
            steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        return Pipeline(steps + [("scale", StandardScaler())])
    plain = [c for c in NUMERIC if c not in SKEWED]
    return ColumnTransformer([("log", numeric_steps(True), SKEWED), ("num", numeric_steps(False), plain)] + encoders)

print(make_preprocessor(linear=True).fit_transform(X.head(1000)).shape)

# Which method have you used to scale you data and why?

# 7. Dimesionality Reduction

# Do you think that dimensionality reduction is needed? Explain Why?

# %%
pca = PCA().fit(make_preprocessor(linear=True).fit_transform(X.iloc[train_idx]))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o")
plt.title("Cumulative explained variance (reference only)")
plt.xlabel("Components")
plt.show()

# Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)

# 8. Data Splitting

# %%
# Split by customer so that no customer appears in both train and test
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train = groups.iloc[train_idx]
assert not set(g_train) & set(groups.iloc[test_idx]), "Customer leakage"
print(X_train.shape, X_test.shape)

# What data splitting ratio have you used and why?

# %%
# Comparison only: a random row split lets the same customer appear in train and test
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
check = Pipeline([("prep", make_preprocessor()),
                  ("clf", RandomForestClassifier(n_estimators=60, random_state=RANDOM_STATE))])
for label, (a, b, c, d) in {"Random row split": (Xa, Xb, ya, yb),
                            "Customer-grouped split": (X_train, X_test, y_train, y_test)}.items():
    pred = clone(check).fit(a, c).predict(b)
    print(f"{label}: accuracy {accuracy_score(d, pred):.3f}, macro F1 {f1_score(d, pred, average='macro'):.3f}")

# 9. Handling Imbalanced Dataset

# Do you think the dataset is imbalanced? Explain Why.

# %%
# Class weights are applied inside each model, so no synthetic rows are created
print(y_train.value_counts(normalize=True).round(3))

# What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)

# 7. ML Model Implementation

# ML Model - 1

# %%
def evaluate(model, name):
    """Score a fitted model on the unseen test customers."""
    pred, proba = model.predict(X_test), model.predict_proba(X_test)
    return {"Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, average="macro"),
            "Recall": recall_score(y_test, pred, average="macro"),
            "F1": f1_score(y_test, pred, average="macro"),
            "ROC_AUC": roc_auc_score(y_test, proba, multi_class="ovr")}

def score_chart(model, name):
    """Bar chart of metrics, confusion matrix and class report."""
    scores = evaluate(model, name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    vals = pd.Series(scores).drop("Model").astype(float)
    axes[0].bar_label(axes[0].bar(vals.index, vals.values), fmt="%.3f")
    axes[0].set_ylim(0, 1)
    axes[0].set_title(name)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, labels=ORDER, ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].grid(False)
    plt.show()
    print(classification_report(y_test, model.predict(X_test)))
    return scores

# 3-fold grouped CV on 3,000 training customers keeps tuning fast; best settings are refit on all training rows
tune_ids = np.random.RandomState(RANDOM_STATE).choice(g_train.unique(), 3000, replace=False)
mask = g_train.isin(tune_ids).values
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

def tune(pipe, params, n_iter):
    """Randomised search with grouped cross-validation, then refit on the full training set."""
    search = RandomizedSearchCV(pipe, params, n_iter=n_iter, cv=cv, scoring="f1_macro",
                                random_state=RANDOM_STATE, refit=False)
    search.fit(X_train[mask], y_train[mask], groups=g_train[mask])
    print("Best parameters:", search.best_params_)
    print(f"Cross-validation macro F1: {search.best_score_:.3f}")
    return clone(pipe).set_params(**search.best_params_).fit(X_train, y_train)

# ML Model 1: Logistic Regression
model1 = Pipeline([("prep", make_preprocessor(linear=True)),
                   ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
model1.fit(X_train, y_train)

# 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.

# %%
results = {}
results["LR base"] = score_chart(model1, "Logistic Regression (baseline)")

# 2. Cross- Validation & Hyperparameter Tuning

# %%
model1_tuned = tune(model1, {"clf__C": [0.01, 0.1, 1, 10]}, n_iter=4)
results["LR tuned"] = score_chart(model1_tuned, "Logistic Regression (tuned)")

# Which hyperparameter optimization technique have you used and why?

# Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.

# ML Model - 2

# 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.

# %%
# ML Model 2: Random Forest
model2 = Pipeline([("prep", make_preprocessor()),
                   ("clf", RandomForestClassifier(n_estimators=60, class_weight="balanced", random_state=RANDOM_STATE))])
model2.fit(X_train, y_train)

# %%
results["RF base"] = score_chart(model2, "Random Forest (baseline)")

# 2. Cross- Validation & Hyperparameter Tuning

# %%
# ML Model 2 with hyperparameter tuning
model2_tuned = tune(model2, {"clf__max_depth": [8, 12, 16],
                             "clf__min_samples_leaf": [5, 20, 50],
                             "clf__max_features": ["sqrt", 0.4]}, n_iter=5)
results["RF tuned"] = score_chart(model2_tuned, "Random Forest (tuned)")

# Which hyperparameter optimization technique have you used and why?

# Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.

# 3. Explain each evaluation metric's indication towards business and the business impact pf the ML model used.

# ML Model - 3

# %%
# ML Model 3: Histogram-based Gradient Boosting
model3 = Pipeline([("prep", make_preprocessor()),
                   ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE))])
model3.fit(X_train, y_train)

# 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.

# %%
results["HGB base"] = score_chart(model3, "Gradient Boosting (baseline)")

# 2. Cross- Validation & Hyperparameter Tuning

# %%
model3_tuned = tune(model3, {"clf__learning_rate": [0.02, 0.05, 0.1],
                             "clf__max_leaf_nodes": [7, 15, 31],
                             "clf__min_samples_leaf": [50, 200, 500],
                             "clf__max_iter": [60, 100, 150]}, n_iter=6)
results["HGB tuned"] = score_chart(model3_tuned, "Gradient Boosting (tuned)")
summary = pd.DataFrame(results).T.drop(columns="Model")
display(summary.astype(float).round(3))

# Which hyperparameter optimization technique have you used and why?

# Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.

# 1. Which Evaluation metrics did you consider for a positive business impact and why?

# 2. Which ML model did you choose from the above created models as your final prediction model and why?

# 3. Explain the model which you have used and the feature importance using any model explainability tool?

# %%
# Final model: HGB tuned. It ties for the best cross-validation F1 and test ROC-AUC, and is compact
best_name, best_model = "HGB tuned", model3_tuned
print("Final model:", best_name)

# Permutation importance: the drop in macro F1 when one feature is shuffled
idx = X_test.sample(4000, random_state=RANDOM_STATE).index
imp = permutation_importance(best_model, X_test.loc[idx], y_test.loc[idx], scoring="f1_macro",
                             n_repeats=3, random_state=RANDOM_STATE)
importance = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
importance.tail(12).plot.barh(figsize=(8, 5), title=f"Permutation importance: {best_name}")
plt.show()
print(importance.tail(8).round(3))

# 8. Future Work (Optional)

# 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.

# %%
MODEL_FILE = "credit_score_model.joblib"
try:
    joblib.dump(best_model, MODEL_FILE, compress=3)
    print("Saved", MODEL_FILE)
except OSError as err:
    print("Could not save the model:", err)

# 2. Again Load the saved model file and try to predict unseen data for a sanity check.

# %%
# Reload and predict a few unseen test records
loaded = joblib.load(MODEL_FILE)
sample = X_test.sample(5, random_state=RANDOM_STATE)
display(pd.DataFrame({"Actual": y_test.loc[sample.index], "Predicted": loaded.predict(sample)}))
assert (loaded.predict(sample) == best_model.predict(sample)).all()

# Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!

# Conclusion

# Hurrah! You have successfully completed your Machine Learning Capstone Project !!!
