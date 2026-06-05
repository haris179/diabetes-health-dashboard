import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PAGE SETUP & CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Diabetes Health Indicators Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global styling for charts to match the report look
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'figure.titlesize': 13,
    'axes.titleweight': 'bold'
})

# Structural mapping dictionaries for readability
AGE_MAPPING = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 
    6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 
    11: "70-74", 12: "75-79", 13: "80+"
}

GEN_HEALTH_MAPPING = {
    1: "1 - Excellent", 2: "2 - Very Good", 3: "3 - Good", 4: "4 - Fair", 5: "5 - Poor"
}

# ==========================================
# 2. DATA LOADING FUNCTION (CACHED)
# ==========================================
@st.cache_data
def load_selected_data(dataset_choice):
    if dataset_choice == "Standard Population Dataset (Imbalanced)":
        filename = "diabetes_012_health_indicators_BRFSS2015.csv"
    else:
        filename = "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
        
    try:
        df = pd.read_csv(filename)
        
        # Determine target column name based on file signature
        target_col = 'Diabetes_012' if 'Diabetes_012' in df.columns else 'Diabetes_binary'
        
        # Map target labels dynamically based on dataset configuration
        if target_col == 'Diabetes_012':
            df['Diabetes_Label'] = df[target_col].map({0.0: 'No Diabetes', 1.0: 'Pre-Diabetes', 2.0: 'Diabetes'})
        else:
            df['Diabetes_Label'] = df[target_col].map({0.0: 'No Diabetes', 1.0: 'Diabetes'})
            
        # Map feature representations for readable visualizations
        df['AgeGroup'] = df['Age'].map(AGE_MAPPING)
        df['GeneralHealth'] = df['GenHlth'].map(GEN_HEALTH_MAPPING)
        
        return df, target_col
    except FileNotFoundError:
        st.error(f"❌ Error: '{filename}' not found. Please ensure it is in the same folder as app.py.")
        st.stop()

# ==========================================
# 3. SIDEBAR CONTROLS & FILTERS
# ==========================================
st.sidebar.header("⚙️ Dashboard Controls")

# A. Dataset Dropdown Selector
dataset_mode = st.sidebar.selectbox(
    "Choose Analysis Dataset:",
    options=[
        "Standard Population Dataset (Imbalanced)", 
        "Balanced 50/50 Split Dataset"
    ]
)

# Load selected data segment
df, target_column = load_selected_data(dataset_mode)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Demographic Filters")

# B. Age Group Multi-Select Filter
all_age_groups = list(AGE_MAPPING.values())
selected_ages = st.sidebar.multiselect(
    "Select Age Groups:",
    options=all_age_groups,
    default=all_age_groups
)

# C. Sex Filter (0 = Female, 1 = Male)
sex_choice = st.sidebar.radio(
    "Gender Category:",
    options=["All", "Female Only", "Male Only"],
    index=0
)

# Apply runtime logical filters to the dataframe slice
filtered_df = df[df['AgeGroup'].isin(selected_ages)] if selected_ages else df

if sex_choice == "Female Only":
    filtered_df = filtered_df[filtered_df['Sex'] == 0.0]
elif sex_choice == "Male Only":
    filtered_df = filtered_df[filtered_df['Sex'] == 1.0]

# ==========================================
# 4. MAIN HEADERS & KEY METRICS (KPIs)
# ==========================================
st.title("📊 Comprehensive Diabetes Patient Analysis Dashboard")
st.markdown(f"**Active View:** Utilizing `{dataset_mode}` based on CDC's BRFSS Survey Profile.")
st.write("---")

# KPI Layout Engine
kpi1, kpi2, kpi3 = st.columns(3)

with kpi1:
    st.metric(label="👥 Cohort Sample Size", value=f"{len(filtered_df):,}")
    
with kpi2:
    if len(filtered_df) > 0:
        if target_column == 'Diabetes_012':
            # Percentage with any degree of risk (Pre-Diabetes or Diabetes)
            diabetic_pct = (filtered_df[target_column] >= 1.0).mean() * 100
            label_text = "Metabolic Risk Rate (Pre + Diab)"
        else:
            diabetic_pct = (filtered_df[target_column] == 1.0).mean() * 100
            label_text = "Diabetes Prevalence"
    else:
        diabetic_pct = 0.0
        label_text = "Diabetes Prevalence"
    st.metric(label=label_text, value=f"{diabetic_pct:.1f}%")
    
with kpi3:
    avg_bmi = filtered_df['BMI'].mean() if len(filtered_df) > 0 else 0.0
    st.metric(label="⚖️ Average Segment BMI", value=f"{avg_bmi:.1f}")

st.write("---")

# ==========================================
# 5. CHARTS AND VISUALIZATION PIPELINE
# ==========================================

# --- ROW 1: Target Distributions & Age Trends ---
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("1. Diabetes Target Status Distribution")
    if len(filtered_df) > 0:
        counts = filtered_df['Diabetes_Label'].value_counts()
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        colors = ['#2b7bba', '#e64552', '#f3a462']
        ax1.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, 
                colors=colors[:len(counts)], wedgeprops={'edgecolor': 'white', 'linewidth': 1})
        plt.tight_layout()
        st.pyplot(fig1)
    else:
        st.warning("No metrics match the current filter selection.")

with row1_col2:
    st.subheader("2. Diabetes Risk Progression Across Age")
    if len(filtered_df) > 0:
        # Compute exact risk ratios across demographic brackets
        age_trend = filtered_df.groupby('AgeGroup')['Diabetes_Label'].apply(
            lambda s: (s != 'No Diabetes').mean() * 100
        ).reindex(all_age_groups).dropna()
        
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        sns.lineplot(x=age_trend.index, y=age_trend.values, marker="o", color="#e64552", lw=2.5, ax=ax2)
        plt.xticks(rotation=45, ha='right')
        ax2.set_ylabel("Diabetes/Pre-Diabetes Rate (%)")
        ax2.set_xlabel("Age Groups")
        plt.tight_layout()
        st.pyplot(fig2)

st.write("---")

# --- ROW 2: Distributions & Secondary Risk Comorbidities ---
row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.subheader("3. BMI Density Profile by Diagnostics")
    if len(filtered_df) > 0:
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        custom_palette = {'No Diabetes': '#2b7bba', 'Diabetes': '#e64552', 'Pre-Diabetes': '#f3a462'}
        sns.histplot(
            data=filtered_df, x="BMI", hue="Diabetes_Label", bins=35, 
            multiple="layer", palette=custom_palette, alpha=0.4, ax=ax3, kde=True
        )
        ax3.set_xlim(12, 60) # Tighten boundaries to discard outliers
        ax3.set_xlabel("Body Mass Index (BMI)")
        plt.tight_layout()
        st.pyplot(fig3)

with row2_col2:
    st.subheader("4. Prevalence of Secondary Risk Factors")
    if len(filtered_df) > 0:
        fig4, ax4 = plt.subplots(figsize=(7, 4.5))
        factors = {
            'High BP': 'HighBP', 'High Chol': 'HighChol', 'Smoker': 'Smoker', 
            'Stroke': 'Stroke', 'Heart Disease': 'HeartDiseaseorAttack', 
            'Heavy Alcohol': 'HvyAlcoholConsump', 'Physical Act.': 'PhysActivity'
        }
        labels_bar = list(factors.keys())
        rates_bar = [filtered_df[col].mean() * 100 for col in factors.values()]
        colors_bar = ['#2b7bba', '#e64552', '#f3a462', '#3cbd7d', '#965ae2', '#1f8fa3', '#4ba3a5']
        
        bars = ax4.bar(labels_bar, rates_bar, color=colors_bar, edgecolor='grey', alpha=0.85)
        ax4.set_ylabel("Percentage (%) Within Selection")
        plt.xticks(rotation=35, ha='right')
        
        for bar in bars:
            yval = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2.0, yval + 1.0, f"{yval:.1f}%", ha='center', va='bottom', fontsize=8)
            
        plt.tight_layout()
        st.pyplot(fig4)

st.write("---")

# --- ROW 3: Core Correlation Metrics Heatmap ---
st.subheader("5. Clinical Metrics Pearson Correlation Heatmap Matrix")
if len(filtered_df) > 0:
    fig5, ax5 = plt.subplots(figsize=(10, 5))
    core_cols = ['BMI', 'Age', 'GenHlth', 'HighBP', 'HighChol', 'Smoker', 'PhysActivity']
    if target_column in filtered_df.columns:
        core_cols.append(target_column)
        
    corr_matrix = filtered_df[core_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax5)
    plt.tight_layout()
    st.pyplot(fig5)