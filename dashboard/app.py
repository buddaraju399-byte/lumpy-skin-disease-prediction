# PART 1 - APPLICATION CONFIGURATION

import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

from utils import (
    ROOT,
    CHARTS_DIR,
    load_data,
    load_model,
    load_report,
    predict_disease
)


# Page configuration

st.set_page_config(
    page_title="Lumpy Skin Disease Analytics",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load custom CSS

css_path = ROOT / "dashboard" / "styles.css"

if css_path.exists():

    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# Load cleaned dataset

df = load_data()


# Load optimized machine learning model

model = load_model()


# Load evaluation reports

geo_results = load_report(
    "geographic_model_performance.csv"
)

random_results = load_report(
    "model_performance_percentage.csv"
)

advanced_summary = load_report(
    "advanced_evaluation_summary.csv"
)

cv_results = load_report(
    "geographic_cross_validation.csv"
)


# Select optimized model results

best_result = geo_results.loc[
    geo_results["Model"] == "Tuned Random Forest"
].iloc[0]


# Sidebar navigation

st.sidebar.title("🐄 LSD Analytics")

st.sidebar.caption(
    "Machine Learning Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Data Analytics",
        "EDA Visualization",
        "Model Performance",
        "Disease Prediction",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    "Optimized Random Forest Loaded"
)

st.sidebar.caption(
    "Academic Research Prototype"
)

# PART 2 - HOME DASHBOARD

if page == "Home":

    st.markdown(
        """
        <div class="dashboard-header">
            <h1>Lumpy Skin Disease Prediction</h1>
            <p>
                Environmental Data Analytics and
                Machine Learning Prediction System
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # DATASET OVERVIEW

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Disease Positive",
        f"{(df['lumpy'] == 1).sum():,}"
    )

    c3.metric(
        "Input Features",
        df.shape[1] - 1
    )

    c4.metric(
        "Available Charts",
        len(list(CHARTS_DIR.glob("*.png")))
    )

    st.divider()

    # MODEL PERFORMANCE

    st.subheader("Optimized Random Forest Performance")

    c1, c2, c3, c4 = st.columns(4)

    for col, metric in zip(
        [c1, c2, c3, c4],
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    ):

        col.metric(
            metric,
            f"{best_result[metric]:.2f}%"
        )

    c5, c6 = st.columns(2)

    c5.metric(
        "ROC-AUC",
        f"{best_result['ROC-AUC']:.2f}%"
    )

    c6.metric(
        "Average Precision",
        f"{best_result['Average Precision']:.2f}%"
    )

    st.caption(
        "Performance measured on one geographic holdout."
    )

    st.info(
        "Tuned geographic cross-validation F1-score: "
        "57.47%. External validation is required."
    )

    st.divider()

    # INTERACTIVE CHARTS

    left, right = st.columns(2)

    with left:

        counts = (
            df["lumpy"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        counts.columns = [
            "Disease Status",
            "Records"
        ]

        counts["Disease Status"] = (
            counts["Disease Status"].map({
                0: "No Disease",
                1: "Disease"
            })
        )

        fig = px.pie(
            counts,
            names="Disease Status",
            values="Records",
            hole=0.55,
            title="Disease Distribution",
            color="Disease Status",
            color_discrete_map={
                "No Disease": "#16A34A",
                "Disease": "#DC2626"
            }
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            geo_results,
            x="F1-Score",
            y="Model",
            orientation="h",
            color="F1-Score",
            color_continuous_scale="Greens",
            title="Geographic Model Comparison",
            text="F1-Score"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%"
        )

        fig.update_layout(
            yaxis={"autorange": "reversed"},
            xaxis_range=[0, 105]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # DATASET PREVIEW

    st.subheader("Cleaned Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.caption(
        "Academic research prototype only. "
        "Not a veterinary diagnostic system."
    )
    # PART 3 - INTERACTIVE DATA ANALYTICS

elif page == "Data Analytics":

    st.title("Interactive Data Analytics")

    st.caption(
        "Explore environmental, geographic "
        "and livestock-related variables."
    )

    # DATASET FILTERS

    st.sidebar.subheader("Dataset Filters")

    selected_status = st.sidebar.multiselect(
        "Disease Status",
        options=[0, 1],
        default=[0, 1],
        format_func=lambda x:
            "Disease" if x == 1 else "No Disease"
    )

    filtered_df = df[
        df["lumpy"].isin(selected_status)
    ].copy()

    if filtered_df.empty:

        st.warning(
            "Select at least one disease category."
        )

        st.stop()

    # DATASET KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Filtered Records",
        f"{len(filtered_df):,}"
    )

    c2.metric(
        "Disease Positive",
        f"{(filtered_df['lumpy'] == 1).sum():,}"
    )

    c3.metric(
        "Disease Negative",
        f"{(filtered_df['lumpy'] == 0).sum():,}"
    )

    c4.metric(
        "Positive Record Share",
        f"{filtered_df['lumpy'].mean() * 100:.2f}%"
    )

    filtered_df["Disease Status"] = (
        filtered_df["lumpy"].map({
            0: "No Disease",
            1: "Disease"
        })
    )

    st.divider()

    # FEATURE SELECTION

    numerical_features = [
        col for col in df.columns
        if col not in [
            "lumpy",
            "dominant_land_cover"
        ]
    ]

    selected_feature = st.selectbox(
        "Select Feature",
        numerical_features,
        index=numerical_features.index("tmp")
    )

    colors = {
        "No Disease": "#16A34A",
        "Disease": "#DC2626"
    }

    # FEATURE DISTRIBUTION

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered_df,
            x=selected_feature,
            color="Disease Status",
            nbins=50,
            opacity=0.65,
            barmode="overlay",
            color_discrete_map=colors,
            title="Feature Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.box(
            filtered_df,
            x="Disease Status",
            y=selected_feature,
            color="Disease Status",
            color_discrete_map=colors,
            title="Disease Status Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # GEOGRAPHIC DISTRIBUTION

    st.subheader("Geographic Distribution")

    fig = px.scatter(
        filtered_df,
        x="x",
        y="y",
        color="Disease Status",
        opacity=0.55,
        color_discrete_map=colors,
        title="Geographic Distribution of Records"
    )

    fig.update_traces(
        marker={"size": 4}
    )

    fig.update_layout(
        height=550,
        xaxis_title="Coordinate X",
        yaxis_title="Coordinate Y"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # CORRELATION HEATMAP

    st.subheader("Correlation Heatmap")

    correlation = filtered_df[
        numerical_features + ["lumpy"]
    ].corr()

    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        text_auto=".2f",
        aspect="auto",
        title="Numerical Feature Correlation"
    )

    fig.update_layout(height=650)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Correlation does not establish causation. "
        "Blank cells may occur for constant variables."
    )

    st.divider()

    # DESCRIPTIVE STATISTICS

    st.subheader("Descriptive Statistics")

    statistics = filtered_df[
        numerical_features
    ].describe().T

    st.dataframe(
        statistics.round(3),
        use_container_width=True
    )

    # FILTERED DATASET

    st.subheader("Filtered Dataset")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=400
    )

    # DOWNLOAD BUTTON

    st.download_button(
        "Download Filtered Dataset",
        data=filtered_df.to_csv(index=False),
        file_name="filtered_lumpy_data.csv",
        mime="text/csv"
    )

    st.caption(
        "Dataset class proportions do not represent "
        "real-world disease prevalence."
    )
    # PART 4 - EDA VISUALIZATION GALLERY

elif page == "EDA Visualization":

    st.title("EDA and Model Visualization")

    st.caption(
        "Explore all exported data analytics and "
        "machine learning evaluation charts."
    )

    # LOAD CHART FILES

    all_charts = sorted(
        CHARTS_DIR.glob("*.png")
    )

    all_charts = [
        path for path in all_charts
        if path.name.split("_")[0].isdigit()
    ]

    def chart_number(path):

        return int(path.name.split("_")[0])

    eda_charts = [
        p for p in all_charts
        if 1 <= chart_number(p) <= 12
    ]

    training_charts = [
        p for p in all_charts
        if 13 <= chart_number(p) <= 15
    ]

    advanced_charts = [
        p for p in all_charts
        if 16 <= chart_number(p) <= 24
    ]

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Charts",
        len(all_charts)
    )

    c2.metric(
        "EDA Charts",
        len(eda_charts)
    )

    c3.metric(
        "Model Training",
        len(training_charts)
    )

    c4.metric(
        "Advanced Evaluation",
        len(advanced_charts)
    )

    st.divider()

    # CHART CATEGORY SELECTION

    category = st.selectbox(
        "Select Chart Category",
        [
            "All Charts",
            "Data Cleaning and EDA",
            "Model Training",
            "Advanced Model Evaluation"
        ]
    )

    if category == "Data Cleaning and EDA":

        chart_files = eda_charts

    elif category == "Model Training":

        chart_files = training_charts

    elif category == "Advanced Model Evaluation":

        chart_files = advanced_charts

    else:

        chart_files = all_charts

    if not chart_files:

        st.warning("No charts available.")
        st.stop()

    st.write(
        f"Available charts in this category: "
        f"{len(chart_files)}"
    )

    # SELECT INDIVIDUAL CHART

    selected_chart = st.selectbox(
        "Select Visualization",
        chart_files,
        format_func=lambda p:
            p.stem.replace("_", " ").title()
    )

    st.subheader(
        selected_chart.stem.replace(
            "_", " "
        ).title()
    )

    st.image(
        str(selected_chart),
        use_container_width=True
    )

    # DOWNLOAD INDIVIDUAL CHART

    st.download_button(
        label="Download Selected Chart",
        data=selected_chart.read_bytes(),
        file_name=selected_chart.name,
        mime="image/png"
    )

    st.divider()

    # COMPLETE CHART GALLERY

    st.subheader("Chart Gallery")

    show_gallery = st.checkbox(
        "Show All Charts in Selected Category"
    )

    if show_gallery:

        columns = st.columns(2)

        for i, chart in enumerate(chart_files):

            with columns[i % 2]:

                st.markdown(
                    f"**{chart.stem.replace('_', ' ').title()}**"
                )

                st.image(
                    str(chart),
                    use_container_width=True
                )

                st.download_button(
                    label="Download Chart",
                    data=chart.read_bytes(),
                    file_name=chart.name,
                    mime="image/png",
                    key=f"download_gallery_{chart.name}"
                )

    st.caption(
        "All visualizations were generated during "
        "the data analysis and model evaluation phases."
    )

    # PART 5 - MODEL PERFORMANCE DASHBOARD

elif page == "Model Performance":

    st.title("Machine Learning Performance")

    st.caption(
        "Compare machine learning models and "
        "evaluate their predictive performance."
    )

    # OPTIMIZED MODEL KPI CARDS

    st.subheader("Optimized Random Forest")

    c1, c2, c3, c4 = st.columns(4)

    for col, metric in zip(
        [c1, c2, c3, c4],
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    ):

        col.metric(
            metric,
            f"{best_result[metric]:.2f}%"
        )

    c5, c6 = st.columns(2)

    c5.metric(
        "ROC-AUC",
        f"{best_result['ROC-AUC']:.2f}%"
    )

    c6.metric(
        "Average Precision",
        f"{best_result['Average Precision']:.2f}%"
    )

    st.caption(
        "Results from one geographic holdout dataset."
    )

    st.divider()

    # EVALUATION METHOD

    st.subheader("Model Performance Comparison")

    evaluation_type = st.radio(
        "Select Evaluation Method",
        [
            "Geographic Validation",
            "Random Split"
        ],
        horizontal=True
    )

    if evaluation_type == "Geographic Validation":

        results = geo_results.copy()

    else:

        results = random_results.copy()

    results = results.sort_values(
        "F1-Score",
        ascending=False
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "Average Precision"
    ]

    selected_metrics = st.multiselect(
        "Select Performance Metrics",
        metrics,
        default=metrics[:4]
    )

    # INTERACTIVE PERFORMANCE CHART

    if selected_metrics:

        plot_data = results.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            plot_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Machine Learning Model Comparison"
        )

        fig.update_layout(
            height=550,
            yaxis_range=[0, 105],
            yaxis_title="Performance (%)",
            xaxis_title="Machine Learning Model"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("Select at least one metric.")

    # PERFORMANCE TABLE

    st.subheader("Detailed Performance Results")

    st.dataframe(
        results.round(2),
        use_container_width=True,
        hide_index=True
    )

    # PERFORMANCE HEATMAP

    st.subheader("Model Performance Heatmap")

    heatmap_data = results.set_index(
        "Model"
    )[metrics]

    fig = px.imshow(
        heatmap_data,
        text_auto=".2f",
        color_continuous_scale="Greens",
        aspect="auto",
        zmin=0,
        zmax=100,
        title="Performance Metrics Heatmap"
    )

    fig.update_layout(height=500)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # HYPERPARAMETER TUNING COMPARISON

    st.subheader("Random Forest Optimization")

    original_rf = geo_results.loc[
        geo_results["Model"] == "Random Forest"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Geographic F1",
        f"{original_rf['F1-Score']:.2f}%"
    )

    c2.metric(
        "Tuned Geographic F1",
        f"{best_result['F1-Score']:.2f}%"
    )

    improvement = (
        best_result["F1-Score"] -
        original_rf["F1-Score"]
    )

    c3.metric(
        "F1 Improvement",
        f"{improvement:.2f} pp"
    )

    fig = px.bar(
        advanced_summary,
        x="Metric",
        y=[
            "Random Split (%)",
            "Geographic Split (%)",
            "Tuned Geographic Model (%)"
        ],
        barmode="group",
        title="Random Forest Evaluation Comparison"
    )

    fig.update_layout(
        height=500,
        yaxis_title="Performance (%)",
        yaxis_range=[0, 105]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # GEOGRAPHIC CROSS-VALIDATION

    st.subheader("Geographic Cross-Validation")

    fig = px.line(
        cv_results,
        x="Fold",
        y=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        markers=True,
        title="Original Random Forest - Five Folds"
    )

    fig.update_layout(
        height=500,
        yaxis_title="Performance (%)",
        xaxis={
            "dtick": 1
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Original Mean CV F1",
        f"{cv_results['F1-Score'].mean():.2f}%"
    )

    tuning_results = load_report(
        "hyperparameter_tuning_results.csv"
    )

    tuned_cv_f1 = (
        tuning_results["mean_test_score"].max() * 100
    )

    c2.metric(
        "Tuned Mean CV F1",
        f"{tuned_cv_f1:.2f}%"
    )

    st.dataframe(
        cv_results.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Geographic cross-validation performance "
        "is lower than the single holdout result. "
        "Independent external validation is required."
    )

    st.divider()

    # FEATURE IMPORTANCE

    st.subheader("Random Forest Feature Importance")

    importance = load_report(
        "random_forest_feature_importance.csv"
    )

    top_n = st.slider(
        "Number of Features",
        min_value=5,
        max_value=min(30, len(importance)),
        value=15
    )

    top_features = (
        importance
        .nlargest(top_n, "Importance")
        .sort_values("Importance")
    )

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Greens",
        title="Original Random Forest Feature Importance"
    )

    fig.update_layout(
        height=600,
        xaxis_title="Feature Importance",
        yaxis_title="Input Feature"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Feature importance measures model reliance "
        "and does not establish disease causation."
    )

    st.divider()

    # ADVANCED EVALUATION CHARTS

    st.subheader("Advanced Evaluation Visualizations")

    evaluation_charts = {
        "Confusion Matrices":
            "16_confusion_matrices.png",

        "ROC Curves":
            "17_roc_curve_comparison.png",

        "Precision-Recall Curves":
            "18_precision_recall_curves.png",

        "Geographic Validation":
            "22_geographic_validation.png",

        "Optimized Confusion Matrix":
            "24_optimized_confusion_matrix.png"
    }

    selected_chart = st.selectbox(
        "Select Evaluation Chart",
        list(evaluation_charts.keys())
    )

    chart_path = (
        CHARTS_DIR /
        evaluation_charts[selected_chart]
    )

    if chart_path.exists():

        st.image(
            str(chart_path),
            use_container_width=True
        )

    else:

        st.warning("Chart file not found.")

    st.divider()

    # DOWNLOAD PERFORMANCE REPORT

    st.subheader("Download Performance Report")

    st.download_button(
        "Download Model Performance CSV",
        data=results.to_csv(index=False),
        file_name="model_performance.csv",
        mime="text/csv"
    )

    st.caption(
        "Academic machine learning research prototype."
    )

    # PART 6 - DISEASE PREDICTION INTERFACE

elif page == "Disease Prediction":

    st.title("Lumpy Skin Disease Prediction")

    st.caption(
        "Generate predictions using the "
        "optimized Random Forest model."
    )

    st.warning(
        "Academic research prototype only. "
        "Not a veterinary diagnostic tool. "
        "Predictions require external validation."
    )

    # INPUT FEATURES

    features = df.drop(
        columns=["lumpy"]
    ).columns.tolist()

    feature_labels = {
        "x": "Coordinate X",
        "y": "Coordinate Y",
        "cld": "Cloud Cover (cld)",
        "dtr": "Diurnal Temperature Range (dtr)",
        "frs": "Frost Days (frs)",
        "pet": "Potential Evapotranspiration (pet)",
        "pre": "Precipitation (pre)",
        "tmn": "Minimum Temperature (tmn)",
        "tmp": "Mean Temperature (tmp)",
        "tmx": "Maximum Temperature (tmx)",
        "vap": "Vapour Pressure (vap)",
        "wet": "Wet Days (wet)",
        "elevation": "Elevation",
        "dominant_land_cover": "Land Cover Category",
        "X5_Ct_2010_Da": "Cattle-related Variable",
        "X5_Bf_2010_Da": "Buffalo-related Variable"
    }

    # PREDICTION MODE

    prediction_mode = st.radio(
        "Select Prediction Mode",
        [
            "Single Prediction",
            "Batch CSV Prediction"
        ],
        horizontal=True
    )

    st.divider()

    # SINGLE PREDICTION

    if prediction_mode == "Single Prediction":

        st.subheader("Enter Input Features")

        st.info(
            "Default values are taken from an existing "
            "dataset record for demonstration."
        )

        example = df.iloc[0]

        input_values = {}

        with st.form("single_prediction_form"):

            columns = st.columns(3)

            for i, feature in enumerate(features):

                with columns[i % 3]:

                    label = feature_labels.get(
                        feature,
                        feature
                    )

                    if feature == "dominant_land_cover":

                        options = sorted(
                            df[feature].unique().tolist()
                        )

                        input_values[feature] = (
                            st.selectbox(
                                label,
                                options=options,
                                index=options.index(
                                    example[feature]
                                )
                            )
                        )

                    else:

                        input_values[feature] = (
                            st.number_input(
                                label,
                                min_value=float(
                                    df[feature].min()
                                ),
                                max_value=float(
                                    df[feature].max()
                                ),
                                value=float(
                                    example[feature]
                                ),
                                format="%.6f"
                            )
                        )

            submitted = st.form_submit_button(
                "Generate Disease Prediction"
            )

        # GENERATE PREDICTION

        if submitted:

            try:

                input_df = pd.DataFrame(
                    [input_values],
                    columns=features
                )

                prediction, probability = (
                    predict_disease(input_df)
                )

                result = int(prediction[0])

                score = float(probability[0])

                st.divider()

                st.subheader("Prediction Results")

                if result == 1:

                    st.warning(
                        "Model Prediction: Disease Positive"
                    )

                else:

                    st.info(
                        "Model Prediction: Disease Negative"
                    )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Positive Class Score",
                    f"{score * 100:.2f}%"
                )

                c2.metric(
                    "Negative Class Score",
                    f"{(1 - score) * 100:.2f}%"
                )

                # PREDICTION GAUGE

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=score * 100,
                        number={"suffix": "%"},
                        title={
                            "text": "Positive Class Score"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100]
                            },
                            "bar": {
                                "color": "#15803D"
                            },
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#DCFCE7"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#FEE2E2"
                                }
                            ],
                            "threshold": {
                                "line": {
                                    "color": "#172B24",
                                    "width": 3
                                },
                                "value": 50
                            }
                        }
                    )
                )

                fig.update_layout(height=350)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # PREDICTION OUTPUT

                output = input_df.copy()

                output["Predicted_Class"] = result

                output["Positive_Class_Score"] = score

                st.subheader("Prediction Details")

                st.dataframe(
                    output,
                    use_container_width=True
                )

                st.download_button(
                    "Download Prediction Result",
                    data=output.to_csv(index=False),
                    file_name="single_prediction.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Model scores are not calibrated "
                    "real-world disease probabilities. "
                    "A negative prediction does not "
                    "rule out disease."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # BATCH CSV PREDICTION

    else:

        st.subheader("Batch CSV Prediction")

        st.write(
            "Upload a CSV containing all "
            "16 required input features."
        )

        # SAMPLE CSV TEMPLATE

        sample_csv = df[features].head(5)

        st.download_button(
            "Download Sample CSV Template",
            data=sample_csv.to_csv(index=False),
            file_name="prediction_template.csv",
            mime="text/csv"
        )

        with st.expander("View Required CSV Columns"):

            st.write(features)

        uploaded_file = st.file_uploader(
            "Upload Prediction Dataset",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:

                batch_df = pd.read_csv(
                    uploaded_file
                )

                if batch_df.empty:

                    st.warning(
                        "The uploaded CSV is empty."
                    )

                    st.stop()

                if len(batch_df) > 50000:

                    st.error(
                        "Maximum 50,000 records allowed."
                    )

                    st.stop()

                st.success(
                    f"{len(batch_df):,} records uploaded."
                )

                st.subheader("Uploaded Dataset Preview")

                st.dataframe(
                    batch_df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Generate Batch Predictions"
                ):

                    with st.spinner(
                        "Generating predictions..."
                    ):

                        predictions, probabilities = (
                            predict_disease(batch_df)
                        )

                        batch_results = batch_df.copy()

                        batch_results[
                            "Predicted_Class"
                        ] = predictions

                        batch_results[
                            "Positive_Class_Score"
                        ] = probabilities

                        batch_results[
                            "Prediction_Label"
                        ] = np.where(
                            predictions == 1,
                            "Disease Positive",
                            "Disease Negative"
                        )

                    st.success(
                        "Batch prediction completed!"
                    )

                    # BATCH KPI CARDS

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Total Predictions",
                        len(batch_results)
                    )

                    c2.metric(
                        "Predicted Positive",
                        int((predictions == 1).sum())
                    )

                    c3.metric(
                        "Predicted Negative",
                        int((predictions == 0).sum())
                    )

                    # BATCH DISTRIBUTION CHART

                    counts = (
                        batch_results["Prediction_Label"]
                        .value_counts()
                        .reset_index()
                    )

                    counts.columns = [
                        "Prediction",
                        "Records"
                    ]

                    fig = px.pie(
                        counts,
                        names="Prediction",
                        values="Records",
                        hole=0.5,
                        title="Batch Prediction Distribution",
                        color="Prediction",
                        color_discrete_map={
                            "Disease Positive": "#DC2626",
                            "Disease Negative": "#16A34A"
                        }
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.subheader("Batch Prediction Results")

                    st.dataframe(
                        batch_results,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Batch Predictions",
                        data=batch_results.to_csv(
                            index=False
                        ),
                        file_name="batch_predictions.csv",
                        mime="text/csv"
                    )

            except Exception as error:

                st.error(
                    f"Batch prediction failed: {error}"
                )

    st.divider()

    st.caption(
        "Input values must follow the original dataset "
        "definitions and measurement units. "
        "Model predictions are for research purposes."
    )

    # PART 7 - ABOUT PROJECT

elif page == "About Project":

    st.markdown(
        """
        <div class="dashboard-header">
            <h1>About the Project</h1>
            <p>Lumpy Skin Disease Prediction Using Machine Learning</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # PROJECT OVERVIEW

    st.subheader("Project Overview")

    st.write(
        """
        This project uses machine learning and data
        analytics to classify Lumpy Skin Disease
        records using environmental, geographic
        and livestock-related features.

        The system includes data preprocessing,
        exploratory data analysis, model training,
        geographic validation, hyperparameter tuning
        and an interactive prediction dashboard.
        """
    )

    st.divider()

    # PROJECT OBJECTIVES

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Clean and preprocess the disease dataset.
        - Analyze environmental and geographic features.
        - Handle class imbalance.
        - Train and compare machine learning models.
        - Evaluate models using multiple performance metrics.
        - Optimize Random Forest using hyperparameter tuning.
        - Develop an interactive Streamlit dashboard.
        - Support single and batch CSV predictions.
        """
    )

    st.divider()

    # DATASET INFORMATION

    st.subheader("Dataset Information")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Records", "24,803")

    c2.metric("Cleaned Records", f"{len(df):,}")

    c3.metric("Input Features", df.shape[1] - 1)

    c4.metric(
        "Total Charts",
        len(list(CHARTS_DIR.glob("*.png")))
    )

    dataset_summary = pd.DataFrame({
        "Description": [
            "Original records",
            "Cleaned records",
            "Disease positive records",
            "Disease negative records",
            "Input features",
            "Target variable",
            "Missing values after cleaning"
        ],
        "Value": [
            "24,803",
            f"{len(df):,}",
            f"{(df['lumpy'] == 1).sum():,}",
            f"{(df['lumpy'] == 0).sum():,}",
            str(df.shape[1] - 1),
            "lumpy",
            str(df.isnull().sum().sum())
        ]
    })

    st.dataframe(
        dataset_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # PROJECT METHODOLOGY

    st.subheader("Project Methodology")

    methodology = [
        "1. Data Collection",
        "2. Data Cleaning and Preprocessing",
        "3. Exploratory Data Analysis",
        "4. Feature Engineering",
        "5. Class Imbalance Handling",
        "6. Machine Learning Model Training",
        "7. Geographic Model Validation",
        "8. Hyperparameter Tuning",
        "9. Streamlit Dashboard Development",
        "10. Prediction and Deployment"
    ]

    for step in methodology:

        st.write(step)

    st.divider()

    # MACHINE LEARNING MODELS

    st.subheader("Machine Learning Algorithms")

    st.markdown(
        """
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - K-Nearest Neighbors
        - Support Vector Machine
        - Gradient Boosting
        - Tuned Random Forest
        """
    )

    st.divider()

    # MODEL RESULTS

    st.subheader("Optimized Model Results")

    st.success(
        "Tuned Random Forest achieved the highest "
        "F1-score on the geographic holdout."
    )

    c1, c2, c3, c4 = st.columns(4)

    for col, metric in zip(
        [c1, c2, c3, c4],
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    ):

        col.metric(
            metric,
            f"{best_result[metric]:.2f}%"
        )

    c5, c6 = st.columns(2)

    c5.metric(
        "ROC-AUC",
        f"{best_result['ROC-AUC']:.2f}%"
    )

    c6.metric(
        "Average Precision",
        f"{best_result['Average Precision']:.2f}%"
    )

    st.caption(
        "These results are from one geographic holdout."
    )

    st.divider()

    # BEST HYPERPARAMETERS

    st.subheader("Optimized Random Forest Parameters")

    parameters = load_report(
        "best_random_forest_parameters.csv"
    )

    st.dataframe(
        parameters,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # TECHNOLOGIES USED

    st.subheader("Technologies Used")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Matplotlib",
            "Seaborn",
            "Plotly",
            "Scikit-learn",
            "Joblib",
            "Streamlit",
            "Jupyter Notebook",
            "Visual Studio Code"
        ],
        "Purpose": [
            "Programming",
            "Data processing",
            "Numerical operations",
            "Data visualization",
            "Statistical visualization",
            "Interactive charts",
            "Machine learning",
            "Model serialization",
            "Web application",
            "Data analysis and experimentation",
            "Development environment"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # PROJECT LIMITATIONS

    st.subheader("Project Limitations")

    st.warning(
        """
        - The dataset contains imbalanced disease classes.
        - Negative records may not represent confirmed
          disease-free animals.
        - Geographic cross-validation results vary
          substantially between folds.
        - Tuned geographic cross-validation F1-score
          was 57.47%.
        - Model scores are not calibrated disease probabilities.
        - Independent external validation is required.
        - This application is not a veterinary diagnostic tool.
        """
    )

    st.divider()

    # FUTURE ENHANCEMENTS

    st.subheader("Future Enhancements")

    st.markdown(
        """
        - Independent geographic and temporal validation.
        - Integration with verified environmental data.
        - Geographic information system integration.
        - Model probability calibration.
        - Mobile-friendly application development.
        - Automated model monitoring and retraining.
        """
    )

    st.divider()

    # CONCLUSION

    st.subheader("Conclusion")

    st.write(
        """
        This project demonstrates an end-to-end machine
        learning workflow for Lumpy Skin Disease
        classification.

        The interactive dashboard provides data exploration,
        model evaluation, visualization and prediction
        capabilities for academic research.
        """
    )

    st.caption(
        "Lumpy Skin Disease Prediction System | "
        "Academic Machine Learning Project"
    )