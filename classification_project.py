import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ClassiWise",
    page_icon="🎯",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7ff;
}

.main-title {
    background: linear-gradient(120deg, #141e30, #3949ab, #6c63ff);
    padding: 30px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.main-title h1 {
    color: white;
    font-size: 42px;
}

.main-title p {
    font-size: 17px;
    color: #e8eaff;
}

.section-title {
    color: #283593;
    font-size: 25px;
    font-weight: bold;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #e0e4ff;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
}

.stButton button {
    background-color: #3949ab;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-title">
    <h1>🎯 ClassiWise</h1>
    <h3>Intelligent Classification & Model Evaluation Platform</h3>
    <p>Explore data • Train ML models • Evaluate performance • Optimize results</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def create_encoder():

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numerical_columns
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", create_encoder())
    ])

    transformers = []

    if numerical_columns:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(
        transformers=transformers
    )


def select_model(model_name):

    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=2000)

    elif model_name == "K-Nearest Neighbors":
        return KNeighborsClassifier()

    elif model_name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)

    else:
        return GaussianNB()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("⚙️ ClassiWise Studio")

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"]
    )

    st.markdown("---")

    st.info("""
    **Workflow**

    1. Upload dataset
    2. Explore data
    3. Select features
    4. Train model
    5. Evaluate results
    6. Optimize KNN
    """)


# --------------------------------------------------
# UPLOAD DATASET
# --------------------------------------------------

if uploaded_file is None:

    st.info("👈 Upload a CSV dataset from the sidebar to get started.")

    st.markdown("""
    ### Welcome to ClassiWise!

    A machine learning platform for:

    - Data exploration
    - Data preprocessing
    - Classification
    - Model evaluation
    - Hyperparameter tuning
    """)

    st.stop()


try:

    df = pd.read_csv(uploaded_file)

except Exception as error:

    st.error(f"Unable to read CSV file: {error}")
    st.stop()


if df.empty or len(df.columns) < 2:

    st.error("Dataset must contain at least two columns.")
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📊 Dataset Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", f"{df.shape[0]:,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isna().sum().sum():,}")
col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")


with st.expander("🔍 Preview Dataset", expanded=True):

    st.dataframe(
        df.head(15),
        use_container_width=True
    )


with st.expander("📋 Dataset Column Information"):

    column_info = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": [str(df[col].dtype) for col in df.columns],
        "Unique Values": [df[col].nunique() for col in df.columns],
        "Missing Values": [df[col].isna().sum() for col in df.columns]
    })

    st.dataframe(
        column_info,
        use_container_width=True
    )


# --------------------------------------------------
# CATEGORICAL COLUMN INSIGHTS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🧭 Classification Insights</div>',
    unsafe_allow_html=True
)

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns


if len(categorical_columns) > 0:

    classification_info = []

    for column in categorical_columns:

        count = df[column].nunique()

        if count == 2:
            classification_type = "Binary Classification"

        elif count <= 50:
            classification_type = "Multi-class Classification"

        else:
            classification_type = "High Cardinality"

        classification_info.append({
            "Column": column,
            "Unique Categories": count,
            "Classification Type": classification_type
        })

    st.dataframe(
        pd.DataFrame(classification_info),
        use_container_width=True
    )


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🧩 Model Configuration</div>',
    unsafe_allow_html=True
)

with st.form("model_form"):

    target_column = st.selectbox(
        "Select Target / Output Column",
        df.columns
    )

    feature_columns = st.multiselect(
        "Select Input / Feature Columns",
        [col for col in df.columns if col != target_column],
        default=[col for col in df.columns if col != target_column]
    )

    model_name = st.selectbox(
        "Choose Classification Model",
        [
            "Logistic Regression",
            "K-Nearest Neighbors",
            "Decision Tree",
            "Naive Bayes"
        ]
    )

    test_percentage = st.slider(
        "Test Data Percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    train_button = st.form_submit_button(
        "🚀 Train & Evaluate Model",
        use_container_width=True
    )


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

if train_button:

    if not feature_columns:

        st.error("Please select at least one input feature.")
        st.stop()

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    # Remove rows with missing target values
    valid_rows = y.notna()

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    if y.nunique() < 2:

        st.error("Target column must contain at least two classes.")
        st.stop()

    class_counts = y.value_counts()

    unique_classes = y.nunique()

    # Detect ID-like or continuous target columns
    if unique_classes > 100 or unique_classes / len(y) > 0.5:

        st.error(
            f"Target '{target_column}' has {unique_classes} unique values. "
            "It may be an ID or continuous numerical column. "
            "Please select a suitable classification target."
        )

        st.dataframe(
            class_counts.head(20),
            use_container_width=True
        )

        st.stop()

    # Check classes with only one record
    if class_counts.min() < 2:

        st.error(
            "Some target classes contain only one record. "
            "Choose another target or use a dataset with more "
            "records for each class."
        )

        st.dataframe(
            class_counts[class_counts < 2],
            use_container_width=True
        )

        st.stop()

    # Encode target labels
    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(
        y.astype(str)
    )

    # Split dataset
    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=test_percentage / 100,
            random_state=42,
            stratify=y_encoded
        )

    except ValueError as error:

        st.error(f"Dataset split error: {error}")
        st.stop()

    # Preprocessing and model pipeline
    preprocessor = create_preprocessor(X_train)

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", select_model(model_name))
    ])

    with st.spinner("Training your machine learning model..."):

        try:

            model_pipeline.fit(
                X_train,
                y_train
            )

            predictions = model_pipeline.predict(X_test)

            train_predictions = model_pipeline.predict(X_train)

        except Exception as error:

            st.error(f"Model training failed: {error}")
            st.stop()

    # Evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    # Save results in session state
    st.session_state["results"] = {
        "model": model_pipeline,
        "model_name": model_name,
        "target": target_column,
        "features": feature_columns,
        "label_encoder": label_encoder,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "train_predictions": train_predictions,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "results" not in st.session_state:
    st.stop()


results = st.session_state["results"]


if (
    results["target"] != target_column
    or results["features"] != feature_columns
    or results["model_name"] != model_name
):

    st.warning("Please click Train & Evaluate to update the results.")
    st.stop()


st.markdown(
    '<div class="section-title">🏆 Model Performance</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Accuracy", f"{results['accuracy']:.3f}")
metric2.metric("Precision", f"{results['precision']:.3f}")
metric3.metric("Recall", f"{results['recall']:.3f}")
metric4.metric("F1 Score", f"{results['f1']:.3f}")


st.success(
    f"{results['model_name']} trained successfully!"
)


# --------------------------------------------------
# RESULTS TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "📈 Evaluation",
    "🔍 Predictions",
    "🛠️ KNN Optimization"
])


# --------------------------------------------------
# EVALUATION TAB
# --------------------------------------------------

with tab1:

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            results["y_test"],
            results["predictions"]
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Classification Report")

        report = classification_report(
            results["y_test"],
            results["predictions"],
            labels=np.arange(
                len(results["label_encoder"].classes_)
            ),
            target_names=[
                str(value)
                for value in results["label_encoder"].classes_
            ],
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True
        )


# --------------------------------------------------
# PREDICTIONS TAB
# --------------------------------------------------

with tab2:

    st.subheader("Actual vs Predicted Values")

    actual_values = results["label_encoder"].inverse_transform(
        results["y_test"]
    )

    predicted_values = results["label_encoder"].inverse_transform(
        results["predictions"]
    )

    prediction_data = pd.DataFrame({
        "Actual": actual_values,
        "Predicted": predicted_values,
        "Correct": actual_values == predicted_values
    })

    st.dataframe(
        prediction_data.head(100),
        use_container_width=True
    )

    st.subheader("Train vs Test Accuracy")

    train_accuracy = accuracy_score(
        results["y_train"],
        results["train_predictions"]
    )

    accuracy_data = pd.DataFrame({
        "Dataset": ["Training", "Testing"],
        "Accuracy": [
            train_accuracy,
            results["accuracy"]
        ]
    })

    st.bar_chart(
        accuracy_data.set_index("Dataset")
    )

    st.download_button(
        "⬇️ Download Prediction Results",
        data=prediction_data.to_csv(index=False),
        file_name="classiwise_predictions.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# KNN OPTIMIZATION TAB
# --------------------------------------------------

with tab3:

    st.subheader("KNN Hyperparameter Optimization")

    if results["model_name"] != "K-Nearest Neighbors":

        st.info(
            "Select K-Nearest Neighbors as your model "
            "and train it to use this feature."
        )

    else:

        search_method = st.radio(
            "Choose Search Method",
            ["Grid Search", "Random Search"],
            horizontal=True
        )

        scoring_metric = st.selectbox(
            "Select Evaluation Metric",
            [
                "accuracy",
                "f1_weighted",
                "precision_weighted",
                "recall_weighted"
            ]
        )

        max_k = st.number_input(
            "Maximum K Value",
            min_value=1,
            max_value=50,
            value=15
        )

        cv_folds = st.slider(
            "Cross Validation Folds",
            min_value=2,
            max_value=5,
            value=3
        )

        if st.button(
            "🔧 Run KNN Optimization",
            use_container_width=True
        ):

            minimum_class_count = pd.Series(
                results["y_train"]
            ).value_counts().min()

            cv = min(
                cv_folds,
                int(minimum_class_count)
            )

            if cv < 2:

                st.error(
                    "Not enough samples for cross-validation."
                )

            else:

                k_values = [
                    k for k in range(1, int(max_k) + 1)
                    if k <= len(results["X_train"])
                ]

                knn_pipeline = Pipeline([
                    (
                        "preprocessor",
                        create_preprocessor(results["X_train"])
                    ),
                    (
                        "classifier",
                        KNeighborsClassifier()
                    )
                ])

                parameter_grid = {
                    "classifier__n_neighbors": k_values,
                    "classifier__weights": [
                        "uniform",
                        "distance"
                    ],
                    "classifier__metric": [
                        "euclidean",
                        "manhattan",
                        "minkowski"
                    ]
                }

                with st.spinner("Optimizing KNN model..."):

                    try:

                        if search_method == "Grid Search":

                            search = GridSearchCV(
                                knn_pipeline,
                                parameter_grid,
                                cv=cv,
                                scoring=scoring_metric,
                                n_jobs=-1
                            )

                        else:

                            search = RandomizedSearchCV(
                                knn_pipeline,
                                parameter_grid,
                                n_iter=min(
                                    20,
                                    len(k_values) * 6
                                ),
                                cv=cv,
                                scoring=scoring_metric,
                                random_state=42,
                                n_jobs=-1
                            )

                        search.fit(
                            results["X_train"],
                            results["y_train"]
                        )

                        tuned_predictions = search.best_estimator_.predict(
                            results["X_test"]
                        )

                        st.success(
                            "KNN optimization completed successfully!"
                        )

                        st.metric(
                            "Best CV Score",
                            f"{search.best_score_:.3f}"
                        )

                        st.json(
                            search.best_params_
                        )

                        tuned_accuracy = accuracy_score(
                            results["y_test"],
                            tuned_predictions
                        )

                        st.metric(
                            "Optimized Test Accuracy",
                            f"{tuned_accuracy:.3f}"
                        )

                    except Exception as error:

                        st.error(
                            f"Optimization failed: {error}"
                        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "🎯 ClassiWise | Intelligent Classification & Model Evaluation Platform"
)