
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

from data_loader import load_dashboard_data
from prediction_model import load_trained_model

# Page configuration
st.set_page_config(
    page_title="Rumour Propagation Analysis",
    page_icon="🔍",
    layout="wide"
)

# Load research data
@st.cache_data
def get_data():
    return load_dashboard_data()

data = get_data()

# Sidebar navigation
st.sidebar.title("Research Dashboard")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Temporal Analysis",
        "Network Analysis",
        "Model Evaluation",
        "Explainable AI",
        "Rumour Prediction"
    ]
)

# Dashboard heading
st.title("Rumour Propagation Analysis Dashboard")

st.caption(
    "Graph Neural Network-Based Rumour Propagation "
    "Classification and Explainability"
)

st.divider()

# ------------------------------------------------
# OVERVIEW PAGE
# ------------------------------------------------

if page == "Overview":

    st.header("Research Overview")

    st.markdown("""
    This research investigates rumour propagation patterns
    using graph-based analysis and Graph Neural Networks.

    The proposed framework uses a Weighted GraphSAGE model
    to classify rumour events into Low, Medium and High
    propagation categories using early propagation information.
    """)

    st.divider()

    # Dataset information
    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Events",
        len(data["temporal_propagation"])
    )

    col2.metric(
        "Training Samples",
        len(data["shap_background"])
    )

    col3.metric(
        "Test Samples",
        len(data["actual_labels"])
    )

    st.divider()

    # Model performance
    st.subheader("Final Model Performance")

    metrics = data["metrics"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['macro_precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['macro_recall'] * 100:.2f}%"
    )

    col4.metric(
        "Macro F1 Score",
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    st.write("**Model:**", metrics["model"])
    st.write("**Observation Window:**",
             f"{metrics['observation_window']} minutes")

    st.divider()

    # Class distribution
    st.subheader("Test Set Propagation Class Distribution")

    class_mapping = {
        0: "Low",
        1: "Medium",
        2: "High"
    }

    label_counts = (
        pd.Series(data["actual_labels"])
        .map(class_mapping)
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
    )

    distribution_df = pd.DataFrame({
        "Propagation Class": label_counts.index,
        "Number of Events": label_counts.values
    })

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            distribution_df,
            names="Propagation Class",
            values="Number of Events",
            title="Distribution of Propagation Classes",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.dataframe(
            distribution_df,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # Class-wise performance
    st.subheader("Class-wise Model Performance")

    report = metrics["classification_report"]

    class_performance = pd.DataFrame([
        {
            "Class": name,
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1 Score": values["f1-score"],
            "Support": int(values["support"])
        }
        for name, values in report.items()
        if name in ["Low", "Medium", "High"]
    ])

    st.dataframe(
        class_performance.style.format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1 Score": "{:.3f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.success(
        "Overview successfully generated using your exported research results."
    )

# ------------------------------------------------
# OTHER PAGES - TEMPORARY PLACEHOLDERS
# ------------------------------------------------


elif page == "Temporal Analysis":

    st.header("Temporal Rumour Propagation Analysis")

    st.markdown("""
    This section examines how rumour propagation evolves
    across different observation periods using the Twitter15 dataset.
    """)

    temporal_df = data["temporal_propagation"]

    # Average propagation growth
    st.subheader("Average Propagation Growth")

    time_columns = [
        "Nodes_10min",
        "Nodes_1hr",
        "Nodes_6hr",
        "Nodes_24hr"
    ]

    time_labels = [
        "10 Minutes",
        "1 Hour",
        "6 Hours",
        "24 Hours"
    ]

    average_nodes = temporal_df[time_columns].mean()

    growth_df = pd.DataFrame({
        "Observation Period": time_labels,
        "Average Nodes": average_nodes.values
    })

    fig = px.line(
        growth_df,
        x="Observation Period",
        y="Average Nodes",
        markers=True,
        title="Average Rumour Propagation Over Time"
    )

    fig.update_layout(
        xaxis_title="Observation Period",
        yaxis_title="Average Number of Nodes"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Summary metrics
    st.subheader("Propagation Statistics")

    col1, col2, col3, col4 = st.columns(4)

    for col, label, value in zip(
        [col1, col2, col3, col4],
        time_labels,
        average_nodes.values
    ):
        col.metric(label, f"{value:.2f}")

    st.divider()

    # Event-level analysis
    st.subheader("Individual Event Analysis")

    selected_event = st.selectbox(
        "Select a Rumour Event",
        temporal_df["Source_Tweet_ID"].astype(str).tolist()
    )

    event_data = temporal_df[
        temporal_df["Source_Tweet_ID"].astype(str) == selected_event
    ]

    if not event_data.empty:

        event_values = event_data[time_columns].iloc[0]

        event_plot_df = pd.DataFrame({
            "Observation Period": time_labels,
            "Number of Nodes": event_values.values
        })

        st.write("**Source Tweet ID:**", selected_event)

        fig_event = px.bar(
            event_plot_df,
            x="Observation Period",
            y="Number of Nodes",
            title="Propagation Growth for Selected Event"
        )

        st.plotly_chart(
            fig_event,
            use_container_width=True
        )

    st.divider()

    # Distribution analysis
    st.subheader("Distribution of Propagation Sizes")

    selected_window = st.selectbox(
        "Choose Observation Period",
        time_columns,
        format_func=lambda x: {
            "Nodes_10min": "10 Minutes",
            "Nodes_1hr": "1 Hour",
            "Nodes_6hr": "6 Hours",
            "Nodes_24hr": "24 Hours"
        }[x]
    )

    fig_dist = px.histogram(
        temporal_df,
        x=selected_window,
        nbins=30,
        title="Distribution of Rumour Propagation Sizes"
    )

    st.plotly_chart(
        fig_dist,
        use_container_width=True
    )

    # Top propagated events
    st.subheader("Top 10 Highly Propagated Events (24 Hours)")

    top_events = (
        temporal_df
        .nlargest(10, "Nodes_24hr")
        [["Source_Tweet_ID", "Nodes_24hr"]]
        .reset_index(drop=True)
    )

    st.dataframe(
        top_events,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Temporal propagation analysis generated successfully."
    )



elif page == "Network Analysis":

    st.header("Rumour Propagation Network Analysis")

    st.markdown("""
    This section examines the structural properties of rumour
    propagation networks using centrality measures and
    Louvain community detection.
    """)

    # ------------------------------------------
    # CENTRALITY ANALYSIS
    # ------------------------------------------

    st.divider()
    st.subheader("Centrality Analysis")

    centrality_options = {
        "Degree Centrality": (
            "all_degree_centrality",
            "Degree_Centrality"
        ),
        "Betweenness Centrality": (
            "all_betweenness_centrality",
            "Betweenness_Centrality"
        ),
        "Closeness Centrality": (
            "all_closeness_centrality",
            "Closeness_Centrality"
        )
    }

    selected_centrality = st.selectbox(
        "Select Centrality Measure",
        list(centrality_options.keys())
    )

    data_key, score_column = centrality_options[selected_centrality]

    centrality_df = data[data_key].copy()

    st.caption(
        "Centrality scores are calculated for individual nodes "
        "within each event propagation network."
    )

    # Event selection
    selected_event = st.selectbox(
        "Select an Event",
        sorted(centrality_df["Source_Tweet_ID"].astype(str).unique()),
        key="centrality_event"
    )

    event_centrality = centrality_df[
        centrality_df["Source_Tweet_ID"].astype(str) == selected_event
    ].copy()

    # Top 10 nodes
    top_nodes = (
    event_centrality
    .nlargest(10, score_column)
    .sort_values(score_column, ascending=True)
    .copy()
)

    top_nodes["Node"] = top_nodes["Node"].astype(str)

    fig_centrality = px.bar(
    top_nodes,
    x=score_column,
    y="Node",
    orientation="h",
    title=f"Top 10 Nodes by {selected_centrality}",
    hover_data=["Source_Tweet_ID"]
)

    fig_centrality.update_layout(
    xaxis_title=f"{selected_centrality} Score",
    yaxis_title="Node ID",
    height=550
)

    fig_centrality.update_yaxes(
    type="category",
    categoryorder="array",
    categoryarray=top_nodes["Node"].tolist()
)

    st.plotly_chart(
    fig_centrality,
    use_container_width=True
)

    # Centrality statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Nodes", len(event_centrality))

    col2.metric(
        "Highest Score",
        f"{event_centrality[score_column].max():.6f}"
    )

    col3.metric(
        "Average Score",
        f"{event_centrality[score_column].mean():.6f}"
    )

    # Centrality distribution
    fig_distribution = px.histogram(
        event_centrality,
        x=score_column,
        nbins=30,
        title=f"{selected_centrality} Distribution"
    )

    fig_distribution.update_layout(
        xaxis_title=selected_centrality,
        yaxis_title="Number of Nodes"
    )

    st.plotly_chart(
        fig_distribution,
        use_container_width=True
    )

    # ------------------------------------------
    # COMMUNITY DETECTION
    # ------------------------------------------

    st.divider()
    st.subheader("Louvain Community Detection")

    community_summary = data["community_summary"].copy()

    event_community_counts = (
        community_summary[
            ["Source_Tweet_ID", "Number_of_Communities"]
        ]
        .drop_duplicates("Source_Tweet_ID")
    )

    fig_communities = px.histogram(
        event_community_counts,
        x="Number_of_Communities",
        nbins=30,
        title="Distribution of Number of Communities Across Events"
    )

    fig_communities.update_layout(
        xaxis_title="Number of Communities",
        yaxis_title="Number of Events"
    )

    st.plotly_chart(
        fig_communities,
        use_container_width=True
    )

    # Community analysis for selected event
    st.subheader("Community Structure of an Event")

    community_event = st.selectbox(
        "Select an Event for Community Analysis",
        sorted(
            community_summary["Source_Tweet_ID"].astype(str).unique()
        ),
        key="community_event"
    )

    selected_summary = community_summary[
        community_summary["Source_Tweet_ID"].astype(str)
        == community_event
    ].copy()

    if not selected_summary.empty:

        number_of_communities = int(
            selected_summary["Number_of_Communities"].iloc[0]
        )

        largest_community = selected_summary.loc[
            selected_summary["Community_Size"].idxmax()
        ]

        col1, col2 = st.columns(2)

        col1.metric("Number of Communities", number_of_communities)

        col2.metric(
            "Largest Community Size",
            int(largest_community["Community_Size"])
        )

        # Community size chart
        fig_sizes = px.bar(
            selected_summary.sort_values("Community_ID"),
            x="Community_ID",
            y="Community_Size",
            title="Community Size Distribution"
        )

        fig_sizes.update_layout(
            xaxis_title="Community ID",
            yaxis_title="Number of Nodes"
        )

        st.plotly_chart(
            fig_sizes,
            use_container_width=True
        )

        # Community details
        st.subheader("Community Details")

        st.dataframe(
            selected_summary[
                ["Community_ID", "Community_Size"]
            ].sort_values("Community_Size", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        # Node membership
        assignments = data["community_assignments"]

        event_assignments = assignments[
            assignments["Source_Tweet_ID"].astype(str)
            == community_event
        ]

        st.subheader("Node-to-Community Assignments")

        st.write(f"Total assigned nodes: {len(event_assignments)}")

        st.dataframe(
            event_assignments.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Showing the first 100 node assignments for the selected event."
        )

    st.success("Centrality and community analysis loaded successfully.")

elif page == "Model Evaluation":
    st.subheader("Confusion Matrix")

    st.divider()

    cm_df = data["confusion_matrix"].set_index("Unnamed: 0")

    cm_df.index.name = "Actual Class"

    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Number of Events"
        },
        title="Confusion Matrix - Weighted GraphSAGE-V5",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Model Performance Comparison")
    
    comparison_df = pd.DataFrame(data["model_comparison"]).T
    
    comparison_df.index.name = "Model"
    comparison_df = comparison_df.reset_index()
    
    comparison_df["Accuracy"] = comparison_df["accuracy"] * 100
    comparison_df["Macro F1"] = comparison_df["macro_f1"] * 100
    
    comparison_display = comparison_df[
        ["Model", "Accuracy", "Macro F1"]
    ].copy()
    
    comparison_display["Accuracy"] = comparison_display["Accuracy"].round(2)
    comparison_display["Macro F1"] = comparison_display["Macro F1"].round(2)
    
    st.dataframe(
        comparison_display,
        use_container_width=True,
        hide_index=True
    )
    
    fig_comparison = px.bar(
        comparison_display,
        x="Model",
        y=["Accuracy", "Macro F1"],
        barmode="group",
        title="Performance Comparison: Weighted GCN vs GAT vs GraphSAGE",
        labels={
            "value": "Performance (%)",
            "variable": "Metric",
            "Model": "Model"
        },
        text_auto=".2f"
    )
    
    fig_comparison.update_layout(
        yaxis_title="Score (%)",
        xaxis_title="Model",
        yaxis_range=[0, 100],
        height=500
    )
    
    st.plotly_chart(fig_comparison, use_container_width=True)

    st.subheader("Model Comparison Insights")

    st.markdown("""
    - **Weighted GCN-V5:** Achieved an accuracy of 63.01% and Macro F1 of 62.69%.
    - **Weighted GAT-V5:** Improved performance, achieving 72.60% accuracy and 72.67% Macro F1.
    - **Weighted GraphSAGE-V5:** Achieved the highest performance, with 75.34% accuracy and 74.71% Macro F1.

    Based on these evaluation results, Weighted GraphSAGE-V5 was selected
    as the final model for predicting misinformation propagation levels.
    """)
    

    st.header("Model Evaluation")

    st.markdown(
        """
        This section evaluates the performance of the
        Weighted GraphSAGE-V5 model in classifying rumour
        propagation into Low, Medium and High categories.
        """
    )

    metrics = data["metrics"]

    st.subheader("Final Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Macro Precision",
        f"{metrics['macro_precision'] * 100:.2f}%"
    )

    col3.metric(
        "Macro Recall",
        f"{metrics['macro_recall'] * 100:.2f}%"
    )

    col4.metric(
        "Macro F1-Score",
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    st.divider()

    st.subheader("Model Configuration")

    st.write(f"**Model:** {metrics['model']}")
    st.write(
        f"**Observation Window:** "
        f"{metrics['observation_window']} minutes"
    )

    st.divider()

    st.subheader("Class-wise Classification Report")

    report = metrics["classification_report"]

    class_results = []

    for label in ["Low", "Medium", "High"]:

        class_results.append({
            "Propagation Class": label,
            "Precision": report[label]["precision"],
            "Recall": report[label]["recall"],
            "F1-Score": report[label]["f1-score"],
            "Support": int(report[label]["support"])
        })

    report_df = pd.DataFrame(class_results)

    st.dataframe(
        report_df.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

elif page == "Explainable AI":

    st.title("Explainable AI (XAI)")
    st.write(
        "Understanding how graph-level features influence "
        "misinformation propagation predictions using SHAP."
    )

    feature_names = [
        "Node Count",
        "Negative Sentiment",
        "Neutral Sentiment",
        "Positive Sentiment",
        "Mean Degree Centrality"
    ]

    class_names = ["Low", "Medium", "High"]

    st.divider()
    st.subheader("Global Feature Importance")

    shap_values = data["shap_values"]

    mean_shap_importance = np.mean(
        np.abs(shap_values),
        axis=(0, 2)
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP Value": mean_shap_importance
    }).sort_values(
        "Mean Absolute SHAP Value",
        ascending=True
    )

    fig_importance = px.bar(
        importance_df,
        x="Mean Absolute SHAP Value",
        y="Feature",
        orientation="h",
        title="Global SHAP Feature Importance",
        text_auto=".5f"
    )

    fig_importance.update_layout(
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="Feature",
        height=450
    )

    st.plotly_chart(fig_importance, use_container_width=True)

    st.divider()
    st.subheader("Class-wise SHAP Feature Importance")

    class_shap_data = []

    for class_index, class_name in enumerate(class_names):

        class_importance = np.mean(
            np.abs(shap_values[:, :, class_index]),
            axis=0
        )

        for feature_index, feature_name in enumerate(feature_names):

            class_shap_data.append({
                "Class": class_name,
                "Feature": feature_name,
                "Mean Absolute SHAP Value": class_importance[feature_index]
            })

    class_shap_df = pd.DataFrame(class_shap_data)

    fig_class_shap = px.bar(
        class_shap_df,
        x="Feature",
        y="Mean Absolute SHAP Value",
        color="Class",
        barmode="group",
        title="Feature Importance Across Prediction Classes",
        text_auto=".4f"
    )

    fig_class_shap.update_layout(
        xaxis_title="Graph-level Features",
        yaxis_title="Mean Absolute SHAP Value",
        height=550,
        xaxis_tickangle=-25
    )

    st.plotly_chart(fig_class_shap, use_container_width=True)

    st.divider()
    st.subheader("SHAP Directional Analysis")

    st.write(
        "This analysis shows how Node Count influences the model's "
        "predictions for each propagation class."
    )

    directional_data = []

    for class_index, class_name in enumerate(class_names):
        for event_index in range(len(data["graph_features"])):

            directional_data.append({
                "Node Count": data["graph_features"][event_index, 0],
                "SHAP Value": shap_values[event_index, 0, class_index],
                "Class": class_name
            })

    directional_df = pd.DataFrame(directional_data)

    fig_directional = px.scatter(
        directional_df,
        x="Node Count",
        y="SHAP Value",
        color="Class",
        facet_col="Class",
        title="Effect of Node Count on Each Propagation Class",
        labels={
            "Node Count": "Node Count",
            "SHAP Value": "SHAP Value"
        },
        opacity=0.7
    )

    fig_directional.add_hline(
        y=0,
        line_dash="dash",
        line_color="black"
    )

    fig_directional.update_layout(height=500)

    st.plotly_chart(
        fig_directional,
        use_container_width=True
    )

    st.divider()
    st.subheader("Individual Event SHAP Explanation")

    event_index = st.selectbox(
        "Select a test event",
        options=list(range(len(data["actual_labels"]))),
        format_func=lambda x: f"Test Event {x + 1}"
    )

    actual_class = class_names[int(data["actual_labels"][event_index])]
    predicted_class = class_names[int(data["predicted_labels"][event_index])]

    st.write(f"**Actual Class:** {actual_class}")
    st.write(f"**Predicted Class:** {predicted_class}")

    st.write("### Feature Contributions to the Predicted Class")

    predicted_class_index = int(data["predicted_labels"][event_index])

    event_shap_values = shap_values[
        event_index, :, predicted_class_index
    ]

    event_explanation_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": event_shap_values,
        "Feature Value": data["graph_features"][event_index]
    })

    event_explanation_df = event_explanation_df.sort_values(
        "SHAP Value",
        ascending=True
    )

    fig_event_shap = px.bar(
        event_explanation_df,
        x="SHAP Value",
        y="Feature",
        orientation="h",
        color="SHAP Value",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        hover_data={
            "Feature Value": ":.4f",
            "SHAP Value": ":.6f"
        },
        text=event_explanation_df["SHAP Value"].round(5),
        title=f"SHAP Contributions for {predicted_class} Prediction"
    )

    fig_event_shap.add_vline(
        x=0,
        line_dash="dash",
        line_color="black"
    )

    fig_event_shap.update_traces(
        textposition="outside"
    )

    fig_event_shap.update_layout(
        xaxis_title="SHAP Contribution",
        yaxis_title="Feature",
        height=450,
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_event_shap,
        use_container_width=True
    )

    st.info("""
    **How to interpret this chart:**

    - **Positive SHAP value:** The feature supports the predicted class.
    - **Negative SHAP value:** The feature opposes the predicted class.
    - **SHAP value near zero:** The feature has little influence.
    - **Larger absolute SHAP value:** Stronger contribution to the model output.

    SHAP values explain feature contributions relative to a baseline.
    They do not represent probabilities or percentages.
    """)


elif page == "Rumour Prediction":

    st.title("Misinformation Propagation Prediction")

    st.write(
        "Predict the propagation level of a misinformation event "
        "using the trained Weighted GraphSAGE-V5 model."
    )





