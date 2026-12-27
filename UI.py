import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from Regression_model import fit_energy_model, get_learning_curve

st.set_page_config(page_title="Energy Consumption Predictor", page_icon="⚡", layout="wide")


@st.cache_resource
def load_model():
    return fit_energy_model()


model, X, X_train, X_test, y_train, y_test, features, target, metrics = load_model()
prepare = model.named_steps["columntransformer"]
reg = model.named_steps["linearregression"]
y_pred = model.predict(X_test)

num_features = X.select_dtypes(include="number").columns.tolist()
encoded_names = [name.split("__", 1)[1] for name in prepare.get_feature_names_out()]

st.title(" Energy Consumption Predictor")
st.caption("Multiple linear regression on building energy data.")

#  Sidebar
with st.sidebar:
    st.header("About")
    st.write("This app scales the numbers, one-hot encodes the categories "
             "and predicts a building's energy consumption.")
    st.metric("R² (test)", f"{metrics['r2']:.4f}")
    st.metric("MSE (test)", f"{metrics['mse']:.6f}")
    st.metric("RMSE (test)", f"{np.sqrt(metrics['mse']):.3f}")
    st.write(f"Train rows: **{len(X_train)}**  \nTest rows: **{len(X_test)}**")

tab_predict, tab_slices, tab_perf = st.tabs(
    [" Predict", " Feature Slices", " Model Performance"]
)

#  Predict-
with tab_predict:
    st.subheader("Enter a building's details")
    cols = st.columns(3)
    values = {}
    for i, feat in enumerate(features):
        with cols[i % 3]:
            if feat not in num_features:
                values[feat] = st.selectbox(feat, sorted(X[feat].unique()))
            elif pd.api.types.is_integer_dtype(X[feat]):
                values[feat] = st.slider(feat, int(X[feat].min()), int(X[feat].max()),
                                         int(round(X[feat].mean())))
            else:
                values[feat] = st.slider(feat, float(X[feat].min()), float(X[feat].max()),
                                         float(X[feat].mean()))

    new_building = pd.DataFrame([values], columns=features)
    encoded = prepare.transform(new_building)[0]
    contrib = encoded * reg.coef_
    st.metric(f"Predicted {target}", f"{contrib.sum() + reg.intercept_:.2f}")

    with st.expander("How was this calculated?"):
        st.write("Prediction = intercept + sum of (weight × encoded value). "
                 "Category columns are 1 if selected and 0 if not.")
        st.dataframe(pd.DataFrame({
            "Feature": encoded_names,
            "Encoded value": encoded.round(3),
            "Weight": reg.coef_.round(3),
            "Contribution": contrib.round(3),
        }), hide_index=True)
        st.write(f"Intercept: **{reg.intercept_:.3f}**")

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(encoded_names, contrib,
                color=["tab:green" if c >= 0 else "tab:red" for c in contrib])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Contribution to the prediction")
        plt.tight_layout()
        st.pyplot(fig)

# Feature slices -
with tab_slices:
    st.subheader("Regression line for each numeric feature")
    st.caption("Other numbers are held at their mean, categories at their most common value.")
    typical = {f: X_train[f].mean() if f in num_features else X_train[f].mode()[0]
               for f in features}
    fig, axes = plt.subplots(1, len(num_features), figsize=(18, 4), sharey=True)
    for ax, feat in zip(axes, num_features):
        x_line = pd.DataFrame([typical] * 100, columns=features)
        x_line[feat] = np.linspace(X[feat].min(), X[feat].max(), 100)
        ax.scatter(X_train[feat], y_train, s=6, alpha=0.4, label="Train data")
        ax.scatter(X_test[feat], y_test, s=6, alpha=0.4, label="Test data")
        ax.plot(x_line[feat], model.predict(x_line), color="red", label="Regression line")
        ax.set_xlabel(feat)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(target)
    axes[0].legend()
    plt.tight_layout()
    st.pyplot(fig)

#  Model performance -
with tab_perf:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Predicted vs Actual")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, y_pred, s=6, alpha=0.4)
        lims = [y_test.min(), y_test.max()]
        ax.plot(lims, lims, color="red", linestyle="--", label="Perfect prediction")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend()
        st.pyplot(fig)
    with c2:
        st.subheader("Residuals")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_pred, y_test - y_pred, s=6, alpha=0.4)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (actual - predicted)")
        st.pyplot(fig)

    st.subheader("Overfitting check: train vs validation error")
    sizes, train_err, val_err = get_learning_curve(model, X_train, y_train)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sizes, train_err, marker="o", label="Train error")
    ax.plot(sizes, val_err, marker="o", label="Validation error")
    ax.set_ylim(0, max(train_err.max(), val_err.max()) * 1.3)
    ax.set_xlabel("Number of training rows")
    ax.set_ylabel("RMSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

    m1, m2, m3 = st.columns(3)
    m1.metric("Train RMSE", f"{train_err[-1]:.5f}")
    m2.metric("Validation RMSE", f"{val_err[-1]:.5f}")
    m3.metric("Gap", f"{val_err[-1] - train_err[-1]:.5f}")
    st.caption("An overfitting model has a train error far below its validation error. "
               "Curves that end close together show no sign of that. "
               "Validation uses 5-fold cross-validation on the training rows only.")

    st.subheader("Model coefficients")
    st.dataframe(pd.DataFrame({"Feature": encoded_names, "Weight": reg.coef_})
                 .sort_values("Weight", ascending=False), hide_index=True)
    st.caption("Numeric weights are per standard deviation. Category weights are compared "
               "with the dropped (first) category.")

    st.subheader("Dataset preview")
    st.dataframe(pd.read_csv("energy_data.csv").head(50))
