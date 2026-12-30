
import pandas as pd
import streamlit as st
from agents.agent_team import build_workflow

st.set_page_config(page_title="AgentAnalyst AI", page_icon="📊", layout="wide")

st.title("🤖 AgentAnalyst AI")
st.caption("Multi-Agent Business Intelligence & Decision Support System")

REQUIRED_COLUMNS = [
    "Order_ID", "Order_Date", "Product", "Region",
    "Quantity", "Unit_Price", "Discount", "Revenue", "Cost", "Profit"
]

with st.sidebar:
    st.header("1. Upload Dataset")
    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    st.info("Required columns:\n" + ", ".join(REQUIRED_COLUMNS))

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    st.success(f"Loaded **{uploaded_file.name}** ({len(df):,} rows, {len(df.columns)} columns)")
    with st.expander("Preview Data"):
        st.dataframe(df.head(10), use_container_width=True)

    question = st.text_input(
        "2. Ask a business question:",
        value="Why did revenue decrease in Q3 compared to Q2?"
    )

    if st.button("Run AgentAnalyst AI", type="primary"):
        if not question.strip():
            st.warning("Please enter a business question.")
        else:
            with st.spinner("Running 5 AI agents via LangGraph..."):
                workflow = build_workflow()
                result = workflow.invoke({"data": df, "question": question})

            a = result["analysis"]
            st.subheader("Key Performance Indicators")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Revenue", f"${a['total_revenue']:,.2f}")
            c2.metric("Total Profit", f"${a['total_profit']:,.2f}")
            c3.metric("Total Orders", f"{a['total_orders']:,}")
            c4.metric("Profit Margin", f"{a['profit_margin_%']}%")

            tab1, tab2, tab3, tab4 = st.tabs([
                "📄 Executive Report",
                "📊 Visualizations",
                "🗄️ SQL Agent",
                "🔍 Research Hypotheses"
            ])

            with tab1:
                st.markdown(result["report"])
                st.download_button(
                    label="⬇️ Download Report (.md)",
                    data=result["report"],
                    file_name="agentanalyst_report.md",
                    mime="text/markdown"
                )

            with tab2:
                st.plotly_chart(result["figures"]["quarterly"], use_container_width=True)
                col_l, col_r = st.columns(2)
                with col_l:
                    st.plotly_chart(result["figures"]["product"], use_container_width=True)
                with col_r:
                    st.plotly_chart(result["figures"]["region"], use_container_width=True)

            with tab3:
                st.code(result["sql_query"], language="sql")
                st.dataframe(pd.DataFrame(result["sql_results"]), use_container_width=True)

            with tab4:
                st.markdown(result["research"])
else:
    st.info("👈 Upload `data/raw/sales_data.csv` (or your own Excel/CSV file) from the sidebar to start.")