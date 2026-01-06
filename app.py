import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, f_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import io

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Bengaluru House Price EDA", layout="wide")
st.title("🏠 Bengaluru House Price – Advanced EDA Dashboard")

# -----------------------------
# Load & Clean Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("bhp.csv")

    # Basic cleaning
    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce')

    # Convert numeric-looking columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                pass

    return df

df = load_data()

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("EDA Controls")

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object"]).columns

# -----------------------------
# Dataset Overview
# -----------------------------
st.subheader("📌 Dataset Overview")
st.write("Shape:", df.shape)
st.dataframe(df.head())

# -----------------------------
# Missing Values
# -----------------------------
st.subheader("📌 Missing Values")
missing = df.isnull().sum()
st.dataframe(missing[missing > 0])

# -----------------------------
# Summary Statistics
# -----------------------------
st.subheader("📌 Summary Statistics")
st.dataframe(df.describe(include='all'))

# -----------------------------
# Univariate Analysis
# -----------------------------
st.subheader("📊 Univariate Analysis")
selected_num = st.selectbox("Select Numeric Feature", numeric_cols)

fig, ax = plt.subplots()
sns.histplot(df[selected_num].dropna(), kde=True, ax=ax)
st.pyplot(fig)

fig, ax = plt.subplots()
sns.boxplot(x=df[selected_num], ax=ax)
st.pyplot(fig)

# -----------------------------
# Price vs Numeric (Regression)
# -----------------------------
if 'price' in df.columns:
    st.subheader("📈 Feature vs Price (Regression & Significance)")

    feature = st.selectbox("Select Feature", [c for c in numeric_cols if c != 'price'])
    clean = df[[feature, 'price']].dropna()

    fig, ax = plt.subplots()
    sns.regplot(x=clean[feature], y=clean['price'], ax=ax, scatter_kws={'alpha':0.4})
    st.pyplot(fig)

    if len(clean) > 2:
        pear_corr, pear_p = pearsonr(clean[feature], clean['price'])
        spear_corr, spear_p = spearmanr(clean[feature], clean['price'])

        st.markdown("### 📐 Statistical Tests")
        st.write(f"**Pearson r:** {pear_corr:.4f}, p-value: {pear_p:.4e}")
        st.write(f"**Spearman ρ:** {spear_corr:.4f}, p-value: {spear_p:.4e}")

# -----------------------------
# ANOVA: Categorical vs Price
# -----------------------------
if 'price' in df.columns and len(categorical_cols) > 0:
    st.subheader("📐 ANOVA: Categorical Feature vs Price")
    cat_col = st.selectbox("Select Categorical Feature", categorical_cols)

    groups = [df[df[cat_col] == cat]['price'].dropna() for cat in df[cat_col].dropna().unique()]

    if len(groups) > 1:
        f_stat, p_val = f_oneway(*groups)
        st.write(f"**F-statistic:** {f_stat:.4f}")
        st.write(f"**P-value:** {p_val:.4e}")

        if p_val < 0.05:
            st.success("Statistically significant difference in prices across categories")
        else:
            st.warning("No statistically significant difference")

# -----------------------------
# Correlation with Price
# -----------------------------
if 'price' in df.columns:
    st.subheader("🔗 Correlation with Price")
    corr_df = df[numeric_cols].corr()[['price']].sort_values(by='price', ascending=False)
    st.dataframe(corr_df)

    fig, ax = plt.subplots(figsize=(6,8))
    sns.heatmap(corr_df, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# -----------------------------
# VIF Analysis
# -----------------------------
if 'price' in df.columns:
    st.subheader("📊 Multicollinearity (VIF)")
    vif_df = df[numeric_cols].dropna()

    vif_data = pd.DataFrame()
    vif_data['Feature'] = vif_df.columns
    vif_data['VIF'] = [variance_inflation_factor(vif_df.values, i) for i in range(vif_df.shape[1])]

    st.dataframe(vif_data.sort_values(by='VIF', ascending=False))

# -----------------------------
# Automatic Feature Ranking
# -----------------------------
if 'price' in df.columns:
    st.subheader("🏆 Automatic Feature Ranking")
    rank_df = df[numeric_cols].corr()['price'].abs().sort_values(ascending=False)
    st.dataframe(rank_df.reset_index().rename(columns={'index':'Feature','price':'Importance'}))

# -----------------------------
# Download PDF Report
# -----------------------------
st.subheader("📄 Download EDA Report")

if st.button("Generate PDF Report"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    story = []
    story.append(Paragraph("Bengaluru House Price – EDA Report", styles['Title']))
    story.append(Paragraph(f"Dataset Shape: {df.shape}", styles['Normal']))

    if 'price' in df.columns:
        story.append(Paragraph("Top Features Affecting Price:", styles['Heading2']))
        for feat, val in rank_df.head(10).items():
            story.append(Paragraph(f"{feat}: {val:.3f}", styles['Normal']))

    doc.build(story)
    buffer.seek(0)

    st.download_button(
        label="Download PDF",
        data=buffer,
        file_name="Bengaluru_House_EDA_Report.pdf",
        mime="application/pdf"
    )
