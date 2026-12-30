
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

from agents.agent_team import build_workflow

st.set_page_config(
    page_title="AgentAnalyst AI",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_workflow():
    return build_workflow()

st.title("📊 AgentAnalyst AI")
st.caption("Multi-Agent AI Platform for Business Intelligence")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section",
    ["Dashboard", "AI Business Analysis", "About"]
)

st.sidebar.markdown("---")
st.sidebar.success("Five-agent architecture")

if page == "Dashboard":

    st.header("Business Analytics Dashboard")

    uploaded_file = st.file_uploader(
        "Upload your sales dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file:

        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Records", f"{len(df):,}")
            col2.metric("Total Columns", len(df.columns))
            col3.metric("Missing Values", int(df.isnull().sum().sum()))

            st.subheader("Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True)

            st.subheader("Column Information")
            st.write(df.dtypes.astype(str).to_dict())

            numeric_cols = df.select_dtypes(include="number").columns

            if len(numeric_cols) > 0:
                st.subheader("Numeric Summary")
                st.dataframe(
                    df[numeric_cols].describe(),
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Could not read dataset: {e}")

    else:
        st.info("Upload a CSV or Excel file to explore your data.")

elif page == "AI Business Analysis":

    st.header("AI-Powered Business Analysis")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx"],
        key="analysis_upload"
    )

    question = st.text_area(
        "Enter your business question",
        value=(
            "Analyze the sales dataset. Identify overall sales performance, "
            "best-performing products or categories, sales trends, "
            "weak-performing areas, and business opportunities. "
            "Provide practical, data-based recommendations."
        ),
        height=150
    )

    if uploaded_file:

        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.success(
                f"Loaded {len(df)} records and {len(df.columns)} columns."
            )

            with st.expander("Preview uploaded dataset"):
                st.dataframe(df.head(10), use_container_width=True)

            if st.button("🚀 Run All Five AI Agents", type="primary"):

                try:
                    with st.spinner(
                        "Your five AI agents are analyzing the dataset..."
                    ):

                        workflow = load_workflow()

                        initial_state = {
                            "question": question,
                            "df": df
                        }

                        result = workflow.invoke(initial_state)

                    st.session_state["analysis_result"] = result
                    st.session_state["analysis_df"] = df

                    st.success("AI business analysis completed!")

                except Exception as e:
                    st.error(f"Workflow execution failed: {e}")
                    st.exception(e)

        except Exception as e:
            st.error(f"Dataset loading failed: {e}")

    result = st.session_state.get("analysis_result")

    if result:

        st.divider()
        st.header("Business Analysis Results")

        tabs = st.tabs([
            "Research",
            "Data Analysis",
            "SQL Results",
            "Visualizations",
            "Final Report"
        ])

        with tabs[0]:
            st.subheader("Research Agent")
            st.write(result.get("research", "No research generated."))

        with tabs[1]:
            st.subheader("Data Analyst Agent")
            analysis = result.get("analysis", {})
            st.json(analysis, expanded=False)

        with tabs[2]:
            st.subheader("SQL Agent")
            sql_result = result.get("sql_result", {})
            st.json(sql_result, expanded=False)

        with tabs[3]:
            st.subheader("Visualization Agent")

            chart_data = result.get("chart_data", {})
            charts = chart_data.get("charts", []) if isinstance(
                chart_data, dict
            ) else []

            if not charts:
                st.info("No charts were returned by the visualization agent.")

            for i, chart in enumerate(charts, 1):

                chart_type = chart.get("type", "").lower()
                title = chart.get("title", f"Chart {i}")

                try:
                    if chart_type == "bar":
                        fig = px.bar(
                            x=chart["x"],
                            y=chart["y"],
                            title=title,
                            labels={"x": "Category", "y": "Value"},
                            text_auto=True
                        )

                    elif chart_type == "histogram":
                        fig = px.histogram(
                            x=chart["values"],
                            title=title
                        )

                    elif chart_type == "line":
                        fig = px.line(
                            x=chart["x"],
                            y=chart["y"],
                            title=title,
                            markers=True
                        )

                    elif chart_type == "pie":
                        fig = px.pie(
                            names=chart["x"],
                            values=chart["y"],
                            title=title
                        )

                    else:
                        st.warning(
                            f"Unsupported chart type: {chart_type}"
                        )
                        continue

                    fig.update_layout(template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    st.warning(f"Could not display chart {i}: {e}")

        with tabs[4]:
            st.subheader("Final Business Report")

            report = result.get("report", "No report generated.")

            if isinstance(report, str):
                st.markdown(report)
                report_text = report
            else:
                st.json(report)
                report_text = str(report)

            st.download_button(
                label="⬇ Download Business Report",
                data=report_text,
                file_name="AgentAnalyst_Business_Report.txt",
                mime="text/plain"
            )

elif page == "About":

    st.header("About AgentAnalyst AI")

    st.write(
        "AgentAnalyst AI is a multi-agent business intelligence "
        "application designed to analyze datasets and generate "
        "data-driven business insights."
    )

    st.subheader("Five Specialized Agents")

    agents = [
        ("Research Agent", "Identifies business questions and hypotheses."),
        ("Data Analyst Agent", "Analyzes datasets and calculates metrics."),
        ("SQL Agent", "Performs SQL-based data analysis."),
        ("Visualization Agent", "Prepares visualization data."),
        ("Report Agent", "Generates business analysis reports.")
    ]

    for name, description in agents:
        st.markdown(f"**{name}** — {description}")

    st.subheader("Technology Stack")
    st.write(
        "Python | Pandas | LangGraph | SQL | Plotly | Streamlit"
    )
