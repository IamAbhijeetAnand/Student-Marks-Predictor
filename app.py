import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import io
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark navy background */
.stApp {
    background: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
div[data-testid="metric-container"] label {
    color: #8b949e !important;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #58a6ff !important;
    font-size: 2rem;
    font-weight: 800;
}

/* Header */
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #58a6ff;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #8b949e;
    font-size: 1rem;
    font-weight: 300;
    margin-bottom: 2rem;
}

/* Section labels */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3fb950;
    margin-bottom: 0.5rem;
}

/* Prediction result box */
.predict-box {
    background: linear-gradient(135deg, #1f2d3d 0%, #162032 100%);
    border: 1px solid #58a6ff44;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}
.predict-label {
    font-family: 'Space Mono', monospace;
    color: #8b949e;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.predict-value {
    font-size: 4rem;
    font-weight: 800;
    color: #58a6ff;
    line-height: 1;
    margin: 0.4rem 0;
}
.predict-grade {
    font-size: 1.1rem;
    font-weight: 600;
    padding: 0.3rem 1rem;
    border-radius: 20px;
    display: inline-block;
    margin-top: 0.5rem;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
    color: #8b949e !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom-color: #58a6ff !important;
}

/* Divider */
hr {
    border-color: #21262d;
}

/* DataFrame */
[data-testid="stDataFrame"] {
    border: 1px solid #21262d;
    border-radius: 10px;
}

/* Slider */
[data-testid="stSlider"] > div > div > div > div {
    background: #58a6ff;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def grade_label(score):
    if score >= 90:
        return "A+", "#3fb950", "🏆"
    elif score >= 80:
        return "A", "#58a6ff", "🌟"
    elif score >= 70:
        return "B", "#d29922", "✅"
    elif score >= 60:
        return "C", "#f78166", "📘"
    else:
        return "D", "#da3633", "⚠️"


def load_data():
    df = pd.read_csv("student_info.csv")
    return df


def clean_data(df):
    return df.fillna(df.mean(numeric_only=True))


def train_model(df):
    X = df[["study_hours"]]
    y = df[["student_marks"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=51
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return model, X_train, X_test, y_train, y_test, score


def make_scatter_fig(X_train, y_train, X_test, y_test, model, highlight_x=None, highlight_y=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    # Grid
    ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")
    ax.set_axisbelow(True)

    # Scatter
    ax.scatter(X_train, y_train, color="#58a6ff", alpha=0.65, s=55, label="Train", zorder=3)
    ax.scatter(X_test, y_test, color="#3fb950", alpha=0.65, s=55, label="Test", zorder=3)

    # Regression line
    x_line = np.linspace(float(X_train.min()) - 0.5, float(X_train.max()) + 0.5, 200)
    y_line = model.predict(x_line.reshape(-1, 1)).flatten()
    ax.plot(x_line, y_line, color="#f78166", linewidth=2.5, label="Regression line", zorder=4)

    # Highlight prediction
    if highlight_x is not None and highlight_y is not None:
        ax.scatter([highlight_x], [highlight_y], color="#ffa657", s=160,
                   zorder=5, edgecolors="#ffffff", linewidths=1.5, label="Your prediction")
        ax.axvline(x=highlight_x, color="#ffa657", linestyle=":", alpha=0.5)
        ax.axhline(y=highlight_y, color="#ffa657", linestyle=":", alpha=0.5)

    # Styling
    ax.set_xlabel("Study Hours", color="#8b949e", fontsize=11)
    ax.set_ylabel("Student Marks", color="#8b949e", fontsize=11)
    ax.set_title("Study Hours vs Student Marks", color="#e6edf3", fontsize=13, fontweight="bold", pad=14)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#21262d")

    legend = ax.legend(framealpha=0.2, facecolor="#161b22", edgecolor="#21262d",
                       labelcolor="#e6edf3", fontsize=9)
    fig.tight_layout()
    return fig


def make_distribution_fig(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("#0d1117")
    cols = [("study_hours", "#58a6ff", "Study Hours"), ("student_marks", "#3fb950", "Student Marks")]
    for ax, (col, color, label) in zip(axes, cols):
        ax.set_facecolor("#161b22")
        ax.hist(df[col].dropna(), bins=20, color=color, alpha=0.8, edgecolor="#0d1117")
        ax.set_xlabel(label, color="#8b949e", fontsize=10)
        ax.set_ylabel("Frequency", color="#8b949e", fontsize=10)
        ax.set_title(f"Distribution of {label}", color="#e6edf3", fontsize=11, pad=10)
        ax.tick_params(colors="#8b949e")
        ax.grid(True, linestyle="--", alpha=0.2, color="#8b949e")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_edgecolor("#21262d")
    fig.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">📂 Data Source</div>', unsafe_allow_html=True)
    data_source = st.radio(
        "", ["Use uploaded dataset", "Upload your own CSV"],
        label_visibility="collapsed"
    )

    uploaded_file = None
    if data_source == "Upload your own CSV":
        uploaded_file = st.file_uploader("Upload CSV (study_hours, student_marks)", type=["csv"])

    st.markdown("---")
    st.markdown('<div class="section-label">⚙️ Model Settings</div>', unsafe_allow_html=True)
    test_size = st.slider("Test Split %", 10, 40, 20, step=5) / 100
    random_state = st.number_input("Random State", value=51, step=1)

    st.markdown("---")
    st.markdown('<div class="section-label">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown("""
<small style='color:#8b949e'>
Predicts student marks from study hours using **Linear Regression**.<br><br>
Built with scikit-learn + Streamlit.
</small>
""", unsafe_allow_html=True)


# ── Load & Process ────────────────────────────────────────────────────────────
@st.cache_data
def get_data(source_key, file_bytes=None):
    if file_bytes:
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv("student_info.csv")
    return df


try:
    if uploaded_file:
        raw_df = get_data("uploaded", uploaded_file.read())
    else:
        raw_df = get_data("default")
except FileNotFoundError:
    st.error("⚠️ `student_info.csv` not found. Please place it alongside `app.py` or upload your own CSV.")
    st.stop()

clean_df = clean_data(raw_df)

# Re-train with sidebar settings
X = clean_df[["study_hours"]]
y = clean_df[["student_marks"]]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state)
)
model = LinearRegression()
model.fit(X_train, y_train)
r2 = model.score(X_test, y_test)
coef = float(model.coef_[0][0])
intercept = float(model.intercept_[0])


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🎓 Student Marks Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Linear Regression · Study Hours → Academic Performance</div>', unsafe_allow_html=True)

# KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Students", len(raw_df))
k2.metric("Missing Values", int(raw_df.isnull().sum().sum()))
k3.metric("R² Score", f"{r2:.4f}")
k4.metric("Model Equation", f"y = {coef:.2f}x + {intercept:.2f}")

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Visualize", "🗂️ Data", "📈 Evaluation"])

# ── Tab 1: Predict ────────────────────────────────────────────────────────────
with tab1:
    col_inp, col_res = st.columns([1, 1], gap="large")

    with col_inp:
        st.markdown('<div class="section-label">Enter Study Hours</div>', unsafe_allow_html=True)
        hours = st.slider(
            "Hours studied per day",
            min_value=0.0,
            max_value=15.0,
            value=5.0,
            step=0.25,
            label_visibility="collapsed"
        )

        st.markdown(f"""
<div style="background:#161b22;border:1px solid #21262d;border-radius:10px;
            padding:1rem 1.25rem;margin:1rem 0;font-family:'Space Mono',monospace;">
  <span style="color:#8b949e;font-size:0.75rem;letter-spacing:0.1em;">EQUATION</span><br>
  <span style="color:#e6edf3;font-size:1.1rem;">
    marks = <span style="color:#58a6ff">{coef:.2f}</span> × 
    <span style="color:#ffa657">{hours:.2f}</span> + 
    <span style="color:#3fb950">{intercept:.2f}</span>
  </span>
</div>
""", unsafe_allow_html=True)

        predict_btn = st.button("🔮 Predict Marks", use_container_width=True, type="primary")

    with col_res:
        if predict_btn or True:   # always show live result
            predicted = model.predict([[hours]])[0][0]
            predicted = max(0, min(100, predicted))
            grade, gcolor, emoji = grade_label(predicted)

            st.markdown(f"""
<div class="predict-box">
  <div class="predict-label">Predicted Score</div>
  <div class="predict-value">{predicted:.1f}</div>
  <div class="predict-grade" style="background:{gcolor}22;color:{gcolor};border:1px solid {gcolor}55;">
    {emoji} Grade {grade}
  </div>
  <div style="margin-top:1rem;color:#8b949e;font-size:0.85rem;">
    Based on <strong style="color:#ffa657">{hours:.2f} hrs/day</strong> of study
  </div>
</div>
""", unsafe_allow_html=True)

            # Progress bar style
            st.progress(int(min(predicted, 100)))


# ── Tab 2: Visualize ──────────────────────────────────────────────────────────
with tab2:
    predicted_val = model.predict([[hours]])[0][0]

    st.markdown('<div class="section-label">Regression Plot</div>', unsafe_allow_html=True)
    fig1 = make_scatter_fig(X_train, y_train, X_test, y_test, model,
                            highlight_x=hours, highlight_y=predicted_val)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Distributions</div>',
                unsafe_allow_html=True)
    fig2 = make_distribution_fig(clean_df)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


# ── Tab 3: Data ───────────────────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-label">Raw Dataset</div>', unsafe_allow_html=True)
        st.dataframe(raw_df, use_container_width=True, height=350)

    with c2:
        st.markdown('<div class="section-label">After Cleaning (nulls filled)</div>',
                    unsafe_allow_html=True)
        st.dataframe(clean_df, use_container_width=True, height=350)

    st.markdown("---")
    st.markdown('<div class="section-label">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(clean_df.describe().round(3), use_container_width=True)

    # Download predicted data
    st.markdown("---")
    st.markdown('<div class="section-label">Export Predictions</div>', unsafe_allow_html=True)
    y_pred_all = model.predict(X)
    export_df = pd.DataFrame(
        np.c_[X.values, y.values, y_pred_all],
        columns=["study_hours", "student_marks_original", "student_marks_predicted"]
    ).round(2)
    csv_bytes = export_df.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download Predictions CSV",
        data=csv_bytes,
        file_name="predicted_data.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ── Tab 4: Evaluation ─────────────────────────────────────────────────────────
with tab4:
    y_pred_test = model.predict(X_test)
    residuals = y_test.values.flatten() - y_pred_test.flatten()
    mae = np.mean(np.abs(residuals))
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{r2:.4f}")
    m2.metric("MAE", f"{mae:.3f}")
    m3.metric("MSE", f"{mse:.3f}")
    m4.metric("RMSE", f"{rmse:.3f}")

    st.markdown("---")
    st.markdown('<div class="section-label">Residuals Plot</div>', unsafe_allow_html=True)

    fig3, ax = plt.subplots(figsize=(9, 4))
    fig3.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.scatter(y_pred_test.flatten(), residuals, color="#58a6ff", alpha=0.7, s=60, zorder=3)
    ax.axhline(0, color="#f78166", linewidth=1.8, linestyle="--")
    ax.set_xlabel("Predicted Marks", color="#8b949e", fontsize=10)
    ax.set_ylabel("Residuals", color="#8b949e", fontsize=10)
    ax.set_title("Residuals vs Predicted", color="#e6edf3", fontsize=12, pad=12)
    ax.tick_params(colors="#8b949e")
    ax.grid(True, linestyle="--", alpha=0.2, color="#8b949e")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#21262d")
    fig3.tight_layout()
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Actual vs Predicted Table</div>',
                unsafe_allow_html=True)
    eval_df = pd.DataFrame({
        "Study Hours": X_test.values.flatten().round(2),
        "Actual Marks": y_test.values.flatten().round(2),
        "Predicted Marks": y_pred_test.flatten().round(2),
        "Error": residuals.round(2),
    })
    st.dataframe(eval_df, use_container_width=True, height=300)