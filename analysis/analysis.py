import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# 1. Load raw CSV exported from Google Forms
df = pd.read_csv("data/raw_responses.csv")

# 2. Rename columns to short variable names
df.columns = [
    "Timestamp", "Consent", "Role", "Age", "Platform", "Frequency", "Method",
    "PU1", "PU2",
    "PS1", "PS2", "PS3", "PS4", "PS5",
    "CS1", "CS2", "CS3", "CS4"
]

# 3. Clean text labels & remove Timestamp for anonymity
df["Role"] = df["Role"].apply(lambda x: "AAU Student" if "Student" in str(x) else "Shopkeeper / Merchant")
df["Age"] = df["Age"].astype(str).str.replace(" ", "", regex=False)
df["Platform"] = df["Platform"].replace({
    "ቴሌብር / telebirr": "telebirr",
    "Commercial Bank of Ethiopia (CBE)": "CBE",
    "Bank of Abyssinia (BoA)": "BoA"
})
df["Frequency"] = df["Frequency"].apply(lambda x: x.split("/")[-1].strip() if "/" in str(x) else str(x).strip())

def clean_method(m):
    m = str(m)
    if "," in m:
        return "Both (App & USSD)"
    elif "USSD" in m:
        return "USSD Menu"
    return "Smartphone App"

df["Method"] = df["Method"].apply(clean_method)

# Ensure Likert columns are numbers
likert_cols = ["PU1", "PU2", "PS1", "PS2", "PS3", "PS4", "PS5", "CS1", "CS2", "CS3", "CS4"]
for c in likert_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df_clean = df.drop(columns=["Timestamp"]).copy()

# 4. Calculate composite scores (average per construct)
df_clean["Usability"] = df_clean[["PU1", "PU2"]].mean(axis=1)
df_clean["Speed"] = df_clean[["PS1", "PS2", "PS3", "PS4", "PS5"]].mean(axis=1)
df_clean["Satisfaction"] = df_clean[["CS1", "CS2", "CS3", "CS4"]].mean(axis=1)

# Save cleaned dataset
df_clean.to_csv("data/cleaned_survey_data.csv", index=False)

# Helper: Cronbach's Alpha
def cronbach_alpha(items):
    k = items.shape[1]
    item_vars = items.var(axis=0, ddof=1)
    total_var = items.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)

# Helper: Simple Multiple Linear Regression (OLS)
def simple_ols(X_df, y_series):
    n = len(y_series)
    p = X_df.shape[1] + 1  # predictors + intercept
    X = np.column_stack([np.ones(n), X_df.values])
    y = y_series.values

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ beta
    residuals = y - y_hat

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    ss_reg = ss_tot - ss_res

    r2 = 1 - (ss_res / ss_tot)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p)

    df_reg = p - 1
    df_res = n - p
    ms_reg = ss_reg / df_reg
    ms_res = ss_res / df_res
    f_stat = ms_reg / ms_res
    f_pval = 1 - stats.f.cdf(f_stat, df_reg, df_res)

    cov_beta = ms_res * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov_beta))
    t_vals = beta / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_vals), df_res))

    # Standardized Beta weights for predictors
    std_betas = [np.nan]
    for i, col in enumerate(X_df.columns, start=1):
        std_betas.append(beta[i] * (X_df[col].std(ddof=1) / y_series.std(ddof=1)))

    table = pd.DataFrame({
        "Predictor": ["Intercept (Constant)"] + list(X_df.columns),
        "B": np.round(beta, 3),
        "Std_Error": np.round(se, 3),
        "Std_Beta": [round(x, 3) if not pd.isna(x) else "-" for x in std_betas],
        "t_value": np.round(t_vals, 3),
        "p_value": [f"{pv:.4f}" for pv in p_vals]
    })
    return table, r2, adj_r2, f_stat, f_pval

# Build simple, easy-to-read report output
lines = []
lines.append(f"=== MOBILE BANKING SURVEY ANALYSIS (N = {len(df_clean)}) ===\n")

# Table 1: Demographics & Usage
lines.append("--- TABLE 1: DEMOGRAPHICS & PLATFORM USAGE ---")
for col, order in [
    ("Role", ["AAU Student", "Shopkeeper / Merchant"]),
    ("Age", ["18-24", "25-34", "34-45", "45+"]),
    ("Platform", ["telebirr", "CBE", "BoA"]),
    ("Frequency", ["Daily", "A few times a week", "Once a week"]),
    ("Method", ["Smartphone App", "Both (App & USSD)", "USSD Menu"])
]:
    counts = df_clean[col].value_counts().reindex(order).dropna().astype(int)
    pcts = (counts / len(df_clean) * 100).round(1)
    tbl = pd.DataFrame({"Count": counts, "Percent (%)": pcts})
    lines.append(f"\n[{col}]\n{tbl.to_string()}")

# Table 2: Reliability
lines.append("\n\n--- TABLE 2: RELIABILITY (CRONBACH'S ALPHA) ---")
alpha_tbl = pd.DataFrame({
    "Construct": ["Payment Usability", "Payment Speed", "Customer Satisfaction"],
    "Items": [2, 5, 4],
    "Cronbach_Alpha": [
        round(cronbach_alpha(df_clean[["PU1", "PU2"]]), 3),
        round(cronbach_alpha(df_clean[["PS1", "PS2", "PS3", "PS4", "PS5"]]), 3),
        round(cronbach_alpha(df_clean[["CS1", "CS2", "CS3", "CS4"]]), 3)
    ]
})
lines.append(alpha_tbl.to_string(index=False))

# Table 3: Overall Descriptives
lines.append("\n\n--- TABLE 3: OVERALL DESCRIPTIVE STATISTICS (1-5 SCALE) ---")
desc = df_clean[["Usability", "Speed", "Satisfaction"]].agg(["count", "mean", "std", "min", "max"]).T.round(3)
lines.append(desc.to_string())

# Table 4: Means by Platform
lines.append("\n\n--- TABLE 4: MEAN SCORES BY PLATFORM ---")
plat_tbl = df_clean.groupby("Platform")[["Usability", "Speed", "Satisfaction"]].agg(["count", "mean", "std"]).round(2)
lines.append(plat_tbl.to_string())

# Table 5: Means by Age Group
age_order = ["18-24", "25-34", "34-45", "45+"]
lines.append("\n\n--- TABLE 5: MEAN SCORES BY AGE GROUP ---")
age_tbl = df_clean.groupby("Age")[["Usability", "Speed", "Satisfaction"]].mean().reindex(age_order).round(2)
age_tbl.insert(0, "N", df_clean["Age"].value_counts().reindex(age_order))
lines.append(age_tbl.to_string())

# Table 6: Means by Role
lines.append("\n\n--- TABLE 6: MEAN SCORES BY ROLE (STUDENTS VS SHOPKEEPERS) ---")
role_tbl = df_clean.groupby("Role")[["Usability", "Speed", "Satisfaction"]].mean().round(2)
role_tbl.insert(0, "N", df_clean["Role"].value_counts())
lines.append(role_tbl.to_string())

# Table 7: Simple Pearson Correlation
lines.append("\n\n--- TABLE 7: PEARSON CORRELATION WITH CUSTOMER SATISFACTION ---")
corr_rows = []
for iv in ["Usability", "Speed"]:
    r, p = stats.pearsonr(df_clean[iv], df_clean["Satisfaction"])
    corr_rows.append({"Variable": iv, "Pearson_r": round(r, 3), "p_value": f"{p:.5f}"})
r_iv, p_iv = stats.pearsonr(df_clean["Usability"], df_clean["Speed"])
corr_rows.append({"Variable": "Usability <-> Speed", "Pearson_r": round(r_iv, 3), "p_value": f"{p_iv:.5f}"})
lines.append(pd.DataFrame(corr_rows).to_string(index=False))

# Table 8: Simple Multiple Regression
reg_tbl, r2, adj_r2, f_stat, f_pval = simple_ols(df_clean[["Usability", "Speed"]], df_clean["Satisfaction"])
lines.append("\n\n--- TABLE 8: MULTIPLE REGRESSION (PREDICTING CUSTOMER SATISFACTION) ---")
lines.append(f"R-squared = {r2:.3f} | Adjusted R-squared = {adj_r2:.3f} | F = {f_stat:.3f} (p = {f_pval:.5f})\n")
lines.append(reg_tbl.to_string(index=False))

# Save text summary and print to console
summary_text = "\n".join(lines)
with open("analysis/results_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary_text)
print(summary_text)

# ================= CHARTS =================

# Graph 1 (Age): Age Group Breakdown by Platform
ct_age_plat = pd.crosstab(df_clean["Age"], df_clean["Platform"]).reindex(age_order).fillna(0)
ax = ct_age_plat[["telebirr", "CBE", "BoA"]].plot(kind="bar", rot=0, figsize=(8, 5))
plt.title("Respondents by Age Group and Primary Platform (N = 41)")
plt.xlabel("Age Group")
plt.ylabel("Number of Respondents")
for container in ax.containers:
    ax.bar_label(container, padding=2)
plt.tight_layout()
plt.savefig("analysis/1_age_and_platform_distribution.png", dpi=300)
plt.close()

# Graph 2 (Age): Mean Usability, Speed, and Satisfaction by Age Group
ax = age_tbl[["Usability", "Speed", "Satisfaction"]].plot(kind="bar", rot=0, figsize=(8, 5))
plt.title("Mean Usability, Speed, and Satisfaction by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Mean Score (1 to 5)")
plt.ylim(0, 5.5)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
plt.tight_layout()
plt.savefig("analysis/2_scores_by_age_group.png", dpi=300)
plt.close()

# Graph 3 (Platform): Mean Usability, Speed, and Satisfaction by Platform
plat_means = df_clean.groupby("Platform")[["Usability", "Speed", "Satisfaction"]].mean().reindex(["telebirr", "CBE", "BoA"])
ax = plat_means.plot(kind="bar", rot=0, figsize=(8, 5))
plt.title("Mean Usability, Speed, and Satisfaction by Platform")
plt.xlabel("Mobile Banking Platform")
plt.ylabel("Mean Score (1 to 5)")
plt.ylim(0, 5.5)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
plt.tight_layout()
plt.savefig("analysis/3_scores_by_platform.png", dpi=300)
plt.close()

# Graph 4 (Regression Trends): Usability & Speed vs. Customer Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, col in zip(axes, ["Usability", "Speed"]):
    x = df_clean[col]
    y = df_clean["Satisfaction"]
    ax.scatter(x, y, alpha=0.75)
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 50)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=1.8)
    ax.set_title(f"{col} vs. Customer Satisfaction")
    ax.set_xlabel(f"Mean {col} Score")
    ax.set_ylabel("Mean Satisfaction Score")
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.8, 5.2)
plt.tight_layout()
plt.savefig("analysis/4_regression_trends.png", dpi=300)
plt.close()

print("\nSaved clean summary to analysis/results_summary.txt and 4 charts to analysis/*.png")