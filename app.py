import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats.mstats import winsorize

# ==== Streamlit Page Config ====
st.set_page_config(page_title="Lab 1 - Streamlit EDA Dashboard", layout="wide")

# ==== Custom CSS Styling ====
st.markdown("""
<style>
body, .main {
    background-color: #fdfdfd;
    color: #2e2e2e;
    font-family: 'Segoe UI', sans-serif;
}

/* ======= HEADER ======= */
.header {
    background: linear-gradient(90deg, #a60000 0%, #800000 100%);
    color: white;
    padding: 1.8rem 3rem;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 1.5rem;
}
.header h1 {
    margin: 0;
    font-size: 2.2rem;
    font-weight: 700;
}
.header p {
    margin-top: 0.4rem;
    font-size: 1.05rem;
    color: #ffeaea;
}

/* ======= TOP NAVIGATION ======= */
.top-nav {
    display: flex;
    justify-content: center;
    gap: 10px;
    background-color: #fff;
    border: 1px solid #ffcccc;
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 2rem;
}
.top-nav button {
    background-color: white;
    border: 1px solid #a60000;
    color: #a60000;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.3s;
}
.top-nav button:hover {
    background-color: #a60000;
    color: white;
}
.top-nav button.active {
    background-color: #a60000;
    color: white;
}

/* ======= CARD ======= */
.card {
    background-color: #fff;
    border-radius: 12px;
    padding: 25px;
    margin-bottom: 25px;
    box-shadow: 0px 2px 8px rgba(0, 0, 0, 0.08);
}
.card h2, .card h3 {
    color: #a60000;
}

/* ======= BUTTONS ======= */
div.stButton > button {
    background-color: #a60000;
    color: white;
    border: none;
    padding: 10px 18px;
    border-radius: 8px;
    font-weight: 600;
    transition: 0.3s;
}
div.stButton > button:hover {
    background-color: #800000;
}

/* ======= UPLOAD CARD ======= */
.upload-reminder {
    background-color: #fff0f0;
    border: 2px dashed #a60000;
    border-radius: 15px;
    text-align: center;
    padding: 60px;
    margin-top: 50px;
    box-shadow: 0px 4px 12px rgba(166, 0, 0, 0.1);
}
.upload-reminder h2 {
    color: #a60000;
    margin-bottom: 10px;
}
.upload-reminder p {
    color: #333;
}
</style>
""", unsafe_allow_html=True)

# ==== HEADER ====
st.markdown("""
<div class="header">
    <h1>Exploratory Data Analysis Dashboard Using Streamlit</h1>
    <p>Upload your dataset, explore trends, visualize relationships, and analyze outliers interactively.</p>
</div>
""", unsafe_allow_html=True)

# ==== FILE UPLOAD ====
st.markdown("### Please Upload a CSV File")
uploaded_file = st.file_uploader("", type=["csv"], label_visibility="collapsed")

if uploaded_file is None:
    st.markdown("""
    <div class="upload-reminder">
        <h2>Upload CSV File to Get Started</h2>
        <p>Please upload a <b>CSV file</b> to explore your dataset.<br>
        Once uploaded, interactive analysis and visualizations will appear here.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    try:
        df = pd.read_csv(uploaded_file, delimiter=';')
        num_cols = df.select_dtypes(include=[np.number]).columns

        # ==== TOP NAVIGATION ====
        nav_tabs = ["Home", "Data Overview", "Visualizations", "Outliers", "Winsorization", "Q&A Insights"]
        cols = st.columns(len(nav_tabs))
        selected_page = None
        for i, page in enumerate(nav_tabs):
            if cols[i].button(page):
                selected_page = page
                st.session_state["active_page"] = page

        if "active_page" not in st.session_state:
            st.session_state["active_page"] = "Home"
        if selected_page is None:
            selected_page = st.session_state["active_page"]

        # ==== PAGE CONTENT ====
        if selected_page == "Home":
            st.markdown("""
            <div class="card">
                <h2>Welcome to the EDA Dashboard </h2>
                <h6>Hello there, this is Sittie Hanifa, please note that this dashboard is still under development, and this is just for compliance with the laboratory activity in Big Data Analytics (ITD105)  </h6>
                <hr>
                <p>Your file has been uploaded successfully. Use the navigation bar above to explore your dataset:</p>
                <ul>
                    <li>View summaries and missing data insights</li>
                    <li>Visualize trends and distributions</li>
                    <li>Detect outliers and perform transformations</li>
                    <li>Apply winsorization to clean extreme values</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        elif selected_page == "Data Overview":
            st.markdown('<div class="card"><h2>Data Overview</h2>', unsafe_allow_html=True)
            st.dataframe(df.head(), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="card"><h3>Summary Statistics</h3>', unsafe_allow_html=True)
                st.write(df.describe())
                st.markdown('</div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="card"><h3>Missing Values</h3>', unsafe_allow_html=True)
                st.write(df.isnull().sum())
                st.markdown('</div>', unsafe_allow_html=True)

        elif selected_page == "Visualizations":
            st.markdown('<div class="card"><h2>Visualizations</h2>', unsafe_allow_html=True)
            viz_type = st.radio(
                "Select Visualization Type:",
                ["Histogram", "Density Plot", "Box Plot", "Scatter Plot", "Correlation Heatmap"],
                horizontal=True
            )
            plot_color = "#a60000"

            # Dropdown for variable selection (not used for Correlation or Scatter)
            if viz_type not in ["Correlation Heatmap", "Scatter Plot"]:
                selected_col = st.selectbox("Select Variable (or choose 'All' to view all):", ["All"] + list(num_cols))

            # ===== HISTOGRAMS =====
            if viz_type == "Histogram":
                if selected_col == "All":
                    st.subheader("Showing All Variables")
                    num_vars = len(num_cols)
                    ncols = 4
                    nrows = int(np.ceil(num_vars / ncols))
                    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 4 * nrows))
                    axes = axes.flatten()
                    for i, col in enumerate(num_cols):
                        axes[i].hist(df[col], bins=15, color=plot_color, edgecolor='black')
                        axes[i].set_title(col)
                    for j in range(i + 1, len(axes)):
                        axes[j].axis("off")
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    df[selected_col].hist(ax=ax, bins=20, color=plot_color)
                    ax.set_title(f"Histogram of {selected_col}")
                    st.pyplot(fig)

            # ===== DENSITY PLOTS =====
            elif viz_type == "Density Plot":
                if selected_col == "All":
                    st.subheader("Showing All Variables")
                    num_vars = len(num_cols)
                    ncols = 4
                    nrows = int(np.ceil(num_vars / ncols))
                    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 4 * nrows))
                    axes = axes.flatten()
                    for i, col in enumerate(num_cols):
                        sns.kdeplot(df[col], fill=True, color=plot_color, ax=axes[i])
                        axes[i].set_title(col)
                    for j in range(i + 1, len(axes)):
                        axes[j].axis("off")
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    sns.kdeplot(df[selected_col], fill=True, color=plot_color, ax=ax)
                    ax.set_title(f"Density Plot of {selected_col}")
                    st.pyplot(fig)

            # ===== BOX PLOTS =====
            elif viz_type == "Box Plot":
                if selected_col == "All":
                    st.subheader("Showing All Variables")
                    num_vars = len(num_cols)
                    ncols = 4
                    nrows = int(np.ceil(num_vars / ncols))
                    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 4 * nrows))
                    axes = axes.flatten()
                    for i, col in enumerate(num_cols):
                        sns.boxplot(x=df[col], ax=axes[i], color="#ffcccc", flierprops=dict(markerfacecolor=plot_color, markersize=4))
                        axes[i].set_title(col)
                    for j in range(i + 1, len(axes)):
                        axes[j].axis("off")
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    sns.boxplot(x=df[selected_col], ax=ax, color="#ffcccc", flierprops=dict(markerfacecolor=plot_color))
                    ax.set_title(f"Box Plot of {selected_col}")
                    st.pyplot(fig)

            # ===== SCATTER PLOT =====
            elif viz_type == "Scatter Plot":
                st.subheader("Scatter Plot Comparison")
                x_col = st.selectbox("Select X-axis:", num_cols)
                y_col = st.selectbox("Select Y-axis:", [col for col in num_cols if col != x_col])

                fig, ax = plt.subplots(figsize=(5, 4))
                sns.scatterplot(x=df[x_col], y=df[y_col], color=plot_color, ax=ax)
                ax.set_title(f"Scatter: {x_col} vs {y_col}")
                st.pyplot(fig)

            # ===== CORRELATION HEATMAP =====
            elif viz_type == "Correlation Heatmap":
                st.subheader("Correlation Heatmap")
                corr = df.corr(numeric_only=True)
                fig, ax = plt.subplots(figsize=(7, 5))
                sns.heatmap(
                    corr,
                    cmap="Reds",
                    annot=True,
                    fmt=".2f",
                    annot_kws={"size": 7},  # Smaller numeric font inside cells
                    cbar_kws={'shrink': 0.6},
                    ax=ax
                )
                plt.xticks(rotation=45, ha="right", fontsize=8)
                plt.yticks(rotation=0, fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)

            st.markdown('</div>', unsafe_allow_html=True)

        elif selected_page == "Outliers":
            st.markdown('<div class="card"><h2>Outlier Detection & Transformations</h2>', unsafe_allow_html=True)

            if len(num_cols) > 0:
                st.write("Outliers are detected using the **Z-Score method** (values beyond ±3 standard deviations).")

                # Calculate Z-scores
                z_scores = np.abs(stats.zscore(df[num_cols]))
                outlier_counts = (z_scores > 3).sum(axis=0)  # returns a NumPy array or Series

                # Convert properly to a DataFrame
                outlier_df = pd.DataFrame({
                    "Column": num_cols,
                    "Outlier Count": outlier_counts
                })

                # Display table of outlier counts
                st.subheader("Outlier Summary per Column")
                st.dataframe(outlier_df, use_container_width=True)

                # Interactive column selection
                selected_col = st.selectbox("Select a column to visualize outliers:", num_cols)

                # Boxplot visualization
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.boxplot(x=df[selected_col], color="#ffcccc", flierprops=dict(markerfacecolor="#a60000", markersize=6))
                ax.set_title(f"Boxplot of {selected_col} (with Outliers)", fontsize=10)
                st.pyplot(fig)

                # Show filtering option
                st.subheader("Remove Outliers (Optional)")
                threshold = st.slider("Z-Score threshold", 2.0, 4.0, 3.0, 0.1)
                filtered_df = df[(np.abs(stats.zscore(df[num_cols])) < threshold).all(axis=1)]
                st.info(f"Rows before: {df.shape[0]}, after filtering: {filtered_df.shape[0]}")

                # Option to download filtered data
                csv = filtered_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Filtered Dataset (CSV)", csv, "filtered_data.csv", "text/csv")

            else:
                st.warning("No numeric columns available for outlier detection.")

            st.markdown('</div>', unsafe_allow_html=True)

        elif selected_page == "Winsorization":
            st.markdown('<div class="card"><h2>Winsorization</h2>', unsafe_allow_html=True)
            if len(num_cols) > 0:
                df_w = df.copy()
                for c in num_cols:
                    df_w[c] = winsorize(df[c], limits=[0.05, 0.05])
                st.success("Winsorization applied (5% on both ends).")
                compare_col = st.selectbox("Select column to compare:", num_cols)
                fig, ax = plt.subplots(1, 2, figsize=(12, 5))
                sns.boxplot(x=df[compare_col], ax=ax[0], color="#ffcccc")
                sns.boxplot(x=df_w[compare_col], ax=ax[1], color="#ffe0e0")
                ax[0].set_title("Original")
                ax[1].set_title("Winsorized")
                st.pyplot(fig)
            else:
                st.warning("No numeric columns available.")
            st.markdown('</div>', unsafe_allow_html=True)

        elif selected_page == "Q&A Insights":
            st.markdown('<div class="card"><h2>Automated Data Insights (Q&A)</h2>', unsafe_allow_html=True)

            st.write("""
            Below are automatically generated analytical insights based on your uploaded dataset.
            These responses adapt depending on the column names, values, and statistical relationships found.
            """)

            # --- Helper to find likely exam score columns ---
            score_cols = [c for c in df.columns if c.lower() in ["g1", "g2", "g3", "final", "exam", "score"]]
            study_cols = [c for c in df.columns if "study" in c.lower()]
            gender_cols = [c for c in df.columns if "sex" in c.lower() or "gender" in c.lower()]

            # --- a. Highest correlation with final exam scores ---
            st.subheader("a. Which features have the highest correlation with the final exam scores (G1, G2, G3)?")
            if len(score_cols) > 0:
                corr = df[num_cols].corr()
                target = score_cols[-1]  # assume last one is final score
                top_corr = corr[target].sort_values(ascending=False).drop(target).head(3)
                st.write(f"The top features most correlated with **{target}** are:")
                st.dataframe(top_corr)
                st.markdown(f"""
                The analysis indicates that **{', '.join(top_corr.index)}** show the strongest positive correlation with the final exam score (**{target}**).
                This means students with higher values in these features tend to perform better in exams, suggesting these variables may influence academic success.
                """)
            else:
                st.warning("No exam score columns detected (e.g., G1, G2, G3).")

            # --- b. Study time correlation with exam performance ---
            st.subheader("b. How does study time correlate with exam performance?")
            if len(study_cols) > 0 and len(score_cols) > 0:
                study_col = study_cols[0]
                target = score_cols[-1]
                corr_val = df[[study_col, target]].corr().iloc[0, 1]
                st.write(f"Correlation between **{study_col}** and **{target}**: {corr_val:.2f}")
                if corr_val > 0.3:
                    insight = "Students who study longer generally perform better in exams."
                elif corr_val < -0.3:
                    insight = "Unexpectedly, higher study time seems linked to lower exam performance — this may indicate stress or burnout."
                else:
                    insight = "There appears to be little to no relationship between study time and exam performance."
                st.markdown(f"**Insight:** {insight}")
            else:
                st.warning("No column related to 'study time' or 'exam score' detected.")

            # --- c. Insights from the boxplot ---
            st.subheader("c. What insights can you draw from the boxplot?")
            if len(score_cols) > 0:
                col = score_cols[-1]
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.boxplot(x=df[col], color="#ffcccc", flierprops=dict(markerfacecolor="#a60000", markersize=6))
                st.pyplot(fig)
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                outliers = ((df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr))).sum()
                st.markdown(f"""
                The boxplot above shows the distribution of **{col}** scores.
                The interquartile range (IQR) is approximately **{iqr:.2f}**, indicating moderate spread.
                About **{outliers}** potential outliers** were detected.
                This suggests that while most students scored around the median, a few scored unusually high or low.
                """)
            else:
                st.warning("No exam score column detected for boxplot analysis.")

            # --- d. Gender impact on final exam score ---
            st.subheader("d. How does gender impact the final exam score?")
            if len(gender_cols) > 0 and len(score_cols) > 0:
                gender_col = gender_cols[0]
                target = score_cols[-1]
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.boxplot(x=df[gender_col], y=df[target], palette=["#ffb3b3", "#a60000"], ax=ax)
                st.pyplot(fig)
                group_means = df.groupby(gender_col)[target].mean()
                st.write(group_means)
                if group_means.max() - group_means.min() > 1:
                    top_gender = group_means.idxmax()
                    st.markdown(f"""
                    On average, **{top_gender}** students scored slightly higher in the final exam.
                    This indicates that gender may have a minor but noticeable influence on exam outcomes.
                    """)
                else:
                    st.markdown("Gender appears to have minimal impact on exam performance based on this dataset.")
            else:
                st.warning("No gender or exam score columns detected.")

            st.markdown('</div>', unsafe_allow_html=True)


    except Exception as e:
        st.error("Error loading file! Ensure it uses the correct delimiter (;) or try a comma (,).")
        st.code(f"{e}", language="text")


