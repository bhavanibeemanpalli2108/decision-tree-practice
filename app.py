import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Universal Classification System",
    layout="wide"
)

# =====================================================
# SIDEBAR CONFIGURATION
# =====================================================
st.sidebar.title("Configuration")
theme = st.sidebar.radio("Theme", ["Light", "Dark"])
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

# =====================================================
# THEME COLORS (PROFESSIONAL GREEN PALETTE)
# =====================================================
if theme == "Dark":
    background = "linear-gradient(135deg, #0b2e1a, #0f3d2e, #102a23)"
    card_bg = "#162e26"
    text_color = "#f1f5f2"
    sub_text_color = "#cbd5d1"
else:
    background = "linear-gradient(135deg, #f0fdf4, #dcfce7, #bbf7d0)"
    card_bg = "#ffffff"
    text_color = "#064e3b"
    sub_text_color = "#475569"

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown(f"""
<style>
.stApp {{
    background: {background};
    color: {text_color};
}}

.card {{
    background-color: {card_bg};
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.10);
    margin-bottom: 20px;
}}

h1 {{
    color: {text_color};
    font-weight: 700;
}}

h2, h3 {{
    color: {text_color};
    font-weight: 600;
}}

p, li, span {{
    color: {sub_text_color};
    font-size: 15px;
}}

label {{
    color: {sub_text_color};
    font-weight: 500;
}}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.title("Decision Tree Classification System")
st.write(
    "This application allows users to either upload a CSV dataset or "
    "select an inbuilt dataset. A Decision Tree classifier is trained, "
    "evaluated, and visualized based on the selected data source."
)

# =====================================================
# DATA SOURCE SELECTION
# =====================================================
if uploaded_file is not None:
    # ---------------- USER CSV ----------------
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset Preview")
    st.dataframe(df.head())

    target_col = st.sidebar.selectbox("Select Target Column", df.columns)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode categorical features
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y.astype(str))
        class_names = np.unique(y).astype(str)
    else:
        class_names = np.unique(y).astype(str)

else:
    # ---------------- INBUILT DATASETS ----------------
    dataset_name = st.sidebar.selectbox(
        "Select Inbuilt Dataset",
        ["Breast Cancer", "Wine", "Digits"]
    )

    if dataset_name == "Breast Cancer":
        data = load_breast_cancer()
    elif dataset_name == "Wine":
        data = load_wine()
    else:
        data = load_digits()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    class_names = np.unique(y).astype(str)

    st.subheader(f"Inbuilt Dataset Preview: {dataset_name}")
    st.dataframe(X.head())

# =====================================================
# TRAIN / TEST SPLIT & MODEL
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# =====================================================
# USER INPUT SECTION
# =====================================================
left, right = st.columns([1.2, 1])

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Input Feature Values")

    user_input = []
    for col in X.columns:
        value = st.slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].mean())
        )
        user_input.append(value)

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# PREDICTION & PROBABILITY
# =====================================================
with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction Results")

    if st.button("Run Prediction", use_container_width=True):
        input_array = np.array(user_input).reshape(1, -1)

        prediction = model.predict(input_array)[0]
        probabilities = model.predict_proba(input_array)[0]

        st.success(f"Predicted Class: {class_names[prediction]}")
        st.info(f"Model Accuracy: {accuracy * 100:.2f}%")

        st.subheader("Prediction Probability Distribution")
        fig, ax = plt.subplots()
        ax.bar(class_names, probabilities)
        ax.set_ylabel("Probability")
        ax.set_xlabel("Class")
        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# DECISION TREE VISUALIZATION
# =====================================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Decision Tree Visualization")

fig, ax = plt.subplots(figsize=(18, 8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=class_names,
    filled=True,
    ax=ax
)
st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# FOOTER
# =====================================================
st.caption(
    "Decision Tree Classification System | CSV and Inbuilt Dataset Support"
)
