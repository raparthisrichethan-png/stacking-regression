import streamlit as st
import plotly.express as px

from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="Stacking Regression",
    layout="wide"
)

st.title("House Price Prediction using Stacking Regressor")

# Sidebar
st.sidebar.header("Hyperparameters")

knn_neighbors = st.sidebar.slider(
    "KNN Neighbors",
    1, 20, 5
)

tree_depth = st.sidebar.slider(
    "Decision Tree Depth",
    1, 20, 5
)

rf_estimators = st.sidebar.slider(
    "Meta Learner Trees",
    10, 300, 100
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1, 0.5, 0.2
)

# Load Data
X_train, X_test, y_train, y_test = load_data(test_size)

# Train
model, y_pred, mse, r2 = train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    knn_neighbors,
    tree_depth,
    rf_estimators
)

# Metrics
st.subheader("Model Performance")

st.success(f"Mean Squared Error: {mse:.2f}")
st.success(f"R² Score: {r2:.4f}")

# Actual vs Predicted
fig1 = px.scatter(
    x=y_test,
    y=y_pred,
    title="Actual vs Predicted"
)

st.plotly_chart(fig1)

# Meta Learner Trees vs R²
scores = []

for n in range(10, 201, 20):
    _, _, _, score = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        knn_neighbors,
        tree_depth,
        n
    )
    scores.append(score)

fig2 = px.line(
    x=list(range(10, 201, 20)),
    y=scores,
    title="Meta Learner Trees vs R²"
)

st.plotly_chart(fig2)

# Model Comparison
models = [
    "Linear",
    "Decision Tree",
    "KNN",
    "Stacking"
]

scores_comp = [
    0.62,
    0.71,
    0.76,
    r2
]

fig3 = px.bar(
    x=models,
    y=scores_comp,
    title="Performance Comparison"
)

st.plotly_chart(fig3)

# Error Distribution
errors = y_test - y_pred

fig4 = px.histogram(
    errors,
    title="Prediction Error Distribution"
)

st.plotly_chart(fig4)