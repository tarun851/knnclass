import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ================================
# PAGE CONFIG
# ================================

st.set_page_config(
    page_title="KNN Classifier - Iris Dataset",
    page_icon="🌸",
    layout="wide"
)

# ================================
# CUSTOM CSS
# ================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ================================
# TITLE
# ================================

st.title("🌸 KNN Classifier using Iris Dataset")

st.markdown("---")

# ================================
# LOAD DATASET
# ================================

data = load_iris()

x = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(x, columns=features)

df['target'] = y

# ================================
# DATA PREVIEW
# ================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# ================================
# CORRELATION MATRIX
# ================================

st.subheader("📌 Correlation Matrix")

corr = df.corr()

fig_corr, ax_corr = plt.subplots(figsize=(8,5))

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    ax=ax_corr
)

plt.title("Feature Correlation Heatmap")

st.pyplot(fig_corr)

# ================================
# VISUALIZATION
# ================================

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- BOXPLOT --------

with col1:

    selected_feature = st.selectbox(
        "Select Feature",
        features
    )

    fig1, ax1 = plt.subplots(figsize=(4,3))

    ax1.boxplot(df[selected_feature])

    ax1.set_title(f"{selected_feature} Boxplot")

    st.pyplot(fig1)

# -------- SCATTER PLOT --------

with col2:

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.scatter(
        df[features[0]],
        df[features[1]],
        c=df['target'],
        alpha=0.7
    )

    ax2.set_xlabel(features[0])

    ax2.set_ylabel(features[1])

    ax2.set_title("Feature Scatter Plot")

    st.pyplot(fig2)

# ================================
# OUTLIER REMOVAL
# ================================

cleaned_df = df.copy()

for i in cleaned_df.columns[:-1]:

    q1 = cleaned_df[i].quantile(0.25)

    q3 = cleaned_df[i].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr

    upper_limit = q3 + 1.5 * iqr

    cleaned_df = cleaned_df[
        (cleaned_df[i] >= lower_limit) &
        (cleaned_df[i] <= upper_limit)
    ]

# ================================
# FEATURES & TARGET
# ================================

x = cleaned_df.drop('target', axis=1)

y = cleaned_df['target']

# ================================
# TRAIN TEST SPLIT
# ================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# ================================
# FEATURE SCALING
# ================================

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)

# ================================
# MODEL
# ================================

model = KNeighborsClassifier()

# ================================
# PARAMETERS
# ================================

params = {

    'n_neighbors': [3,5,7,9,11],

    'weights': ['uniform', 'distance'],

    'metric': ['minkowski'],

    'p': [1,2,3,4]

}

# ================================
# GRIDSEARCHCV
# ================================

grid = GridSearchCV(

    estimator=model,

    param_grid=params,

    cv=5,

    scoring='accuracy',

    n_jobs=-1

)

grid.fit(x_train, y_train)

# ================================
# BEST MODEL
# ================================

best_model = grid.best_estimator_

# ================================
# PREDICTIONS
# ================================

y_pred = best_model.predict(x_test)

# ================================
# METRICS
# ================================

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(y_test, y_pred)

# ================================
# PERFORMANCE
# ================================

st.subheader("📊 Model Performance")

m1 = st.columns(1)[0]

with m1:

    st.metric(
        "Accuracy Score",
        round(accuracy, 4)
    )

# ================================
# BEST PARAMETERS
# ================================

st.subheader("⚙️ Best Parameters")

st.write(grid.best_params_)

# ================================
# CONFUSION MATRIX HEATMAP
# ================================

st.subheader("🔥 Confusion Matrix Heatmap")

fig3, ax3 = plt.subplots(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=data.target_names,
    yticklabels=data.target_names
)

ax3.set_xlabel("Predicted Labels")

ax3.set_ylabel("Actual Labels")

ax3.set_title("Confusion Matrix")

st.pyplot(fig3)

# ================================
# CLASSIFICATION REPORT
# ================================

st.subheader("📄 Classification Report")

st.text(report)

# ================================
# ACTUAL VS PREDICTED
# ================================

st.subheader("📉 Actual vs Predicted")

fig4, ax4 = plt.subplots(figsize=(6,4))

ax4.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

ax4.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

ax4.set_xlabel("Actual Classes")

ax4.set_ylabel("Predicted Classes")

ax4.set_title("Actual vs Predicted Classes")

st.pyplot(fig4)

# ================================
# USER INPUT
# ================================

st.markdown("---")

st.subheader("🌸 Predict Iris Flower Class")

c1, c2 = st.columns(2)

with c1:

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.0
    )

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.0
    )

with c2:

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.0
    )

# ================================
# INPUT DATA
# ================================

input_df = pd.DataFrame([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]], columns=x.columns)

# ================================
# SCALE INPUT
# ================================

input_scaled = scaler.transform(input_df)

# ================================
# PREDICTION
# ================================

prediction = best_model.predict(input_scaled)

predicted_class = data.target_names[prediction[0]]

# ================================
# BUTTON
# ================================

if st.button("Predict Flower"):

    st.success(
        f"🌸 Predicted Flower Class: {predicted_class}"
    )

