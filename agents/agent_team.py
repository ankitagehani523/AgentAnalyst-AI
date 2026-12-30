import re
import sqlite3
from typing import Any, TypedDict

import pandas as pd
import plotly.express as px
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


# ---------------------------------------
# 1. LOCAL AI MODEL (Ollama)
# ---------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


def ask_ai(prompt: str) -> str:
    try:
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as e:
        return f"AI explanation unavailable (check if Ollama is running): {e}"


# ---------------------------------------
# 2. SHARED LANGGRAPH STATE
# ---------------------------------------
class AgentState(TypedDict, total=False):
    data: Any
    question: str
    research: str
    analysis: dict
    sql_query: str
    sql_results: Any
    chart_data: list
    figures: dict
    report: str


# ---------------------------------------
# AGENT 1: RESEARCH AGENT
# ---------------------------------------
def research_agent(state: AgentState) -> dict:
    question = state["question"]
    prompt = (
        "You are a senior Business Research Analyst. "
        "List 3-4 concise, realistic business hypotheses or external factors "
        "that could explain the issue in this question. Do NOT invent numbers.\n\n"
        f"Question: {question}"
    )
    findings = ask_ai(prompt)
    return {"research": findings}


# ---------------------------------------
# AGENT 2: DATA ANALYST AGENT
# ---------------------------------------
def data_analyst_agent(state: AgentState) -> dict:
    df = state["data"].copy()
    df["Order_Date"] = pd.to_datetime(df["Order_Date"])

    total_revenue = round(float(df["Revenue"].sum()), 2)
    total_profit = round(float(df["Profit"].sum()), 2)
    total_orders = int(df["Order_ID"].nunique())
    aov = round(total_revenue / total_orders, 2) if total_orders > 0 else 0.0
    profit_margin = round((total_profit / total_revenue) * 100, 2) if total_revenue > 0 else 0.0

    quarterly = df.groupby(df["Order_Date"].dt.to_period("Q"))["Revenue"].sum()
    quarterly_dict = {str(k): round(float(v), 2) for k, v in quarterly.items()}

    product_rev = df.groupby("Product")["Revenue"].sum().sort_values(ascending=False)
    regional_rev = df.groupby("Region")["Revenue"].sum().sort_values(ascending=False)

    q_compare = {}
    if pd.Period("2025Q2") in quarterly.index and pd.Period("2025Q3") in quarterly.index:
        q2 = float(quarterly.loc[pd.Period("2025Q2")])
        q3 = float(quarterly.loc[pd.Period("2025Q3")])
        change_pct = round(((q3 - q2) / q2) * 100, 2) if q2 else 0.0
        q_compare = {"Q2_Revenue": round(q2, 2), "Q3_Revenue": round(q3, 2), "Q2_to_Q3_Change_%": change_pct}

    analysis = {
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "total_orders": total_orders,
        "average_order_value": aov,
        "profit_margin_%": profit_margin,
        "quarterly_revenue": quarterly_dict,
        "product_revenue": {k: round(float(v), 2) for k, v in product_rev.items()},
        "regional_revenue": {k: round(float(v), 2) for k, v in regional_rev.items()},
        "q2_q3_comparison": q_compare,
    }
    return {"analysis": analysis}


# ---------------------------------------
# AGENT 3: SQL AGENT (SAFE READ-ONLY)
# ---------------------------------------
def _clean_sql(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    return text


def _validate_sql(query: str) -> str:
    cleaned = query.strip().lower()
    if not cleaned.startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in cleaned.rstrip(";"):
        raise ValueError("Multiple SQL statements are not allowed.")
    forbidden = ["insert", "update", "delete", "drop", "alter", "create", "replace", "attach", "detach", "pragma"]
    for word in forbidden:
        if re.search(rf"\b{word}\b", cleaned):
            raise ValueError(f"Unsafe SQL keyword detected: {word}")
    return query.strip().rstrip(";")


def sql_agent(state: AgentState) -> dict:
    df = state["data"].copy()
    df["Order_Date"] = pd.to_datetime(df["Order_Date"]).dt.strftime("%Y-%m-%d")

    conn = sqlite3.connect(":memory:")
    df.to_sql("sales", conn, if_exists="replace", index=False)
    conn.execute("PRAGMA query_only=ON;")

    schema = (
        "Table: sales\n"
        "Columns: Order_ID (TEXT), Order_Date (TEXT YYYY-MM-DD), Product (TEXT), "
        "Region (TEXT), Quantity (INT), Unit_Price (REAL), Discount (REAL), "
        "Revenue (REAL), Cost (REAL), Profit (REAL)"
    )

    prompt = (
        "Write ONLY a single valid SQLite SELECT query to help answer the user question. "
        "No explanation, no markdown, no extra text.\n\n"
        f"{schema}\n\nQuestion: {state['question']}"
    )

    fallback_query = (
        "SELECT Product, ROUND(SUM(Revenue), 2) AS Total_Revenue, "
        "ROUND(SUM(Profit), 2) AS Total_Profit, COUNT(DISTINCT Order_ID) AS Orders "
        "FROM sales GROUP BY Product ORDER BY Total_Revenue DESC"
    )

    ai_sql = _clean_sql(ask_ai(prompt))
    try:
        safe_query = _validate_sql(ai_sql)
        sql_df = pd.read_sql_query(safe_query, conn)
        used_query = safe_query
    except Exception:
        sql_df = pd.read_sql_query(fallback_query, conn)
        used_query = fallback_query

    conn.close()
    return {"sql_query": used_query, "sql_results": sql_df.to_dict(orient="records")}


# ---------------------------------------
# AGENT 4: VISUALIZATION AGENT
# ---------------------------------------
def visualization_agent(state: AgentState) -> dict:
    analysis = state["analysis"]

    q_df = pd.DataFrame(
        [{"Quarter": k, "Revenue": v} for k, v in analysis["quarterly_revenue"].items()]
    )
    p_df = pd.DataFrame(
        [{"Product": k, "Revenue": v} for k, v in analysis["product_revenue"].items()]
    ).sort_values("Revenue", ascending=True)
    r_df = pd.DataFrame(
        [{"Region": k, "Revenue": v} for k, v in analysis["regional_revenue"].items()]
    )

    fig_quarter = px.bar(q_df, x="Quarter", y="Revenue", text_auto=".2s", title="Quarterly Revenue")
    fig_product = px.bar(p_df, x="Revenue", y="Product", orientation="h", title="Revenue by Product")
    fig_region = px.pie(r_df, names="Region", values="Revenue", title="Revenue Share by Region")

    return {
        "chart_data": q_df.to_dict(orient="records"),
        "figures": {
            "quarterly": fig_quarter,
            "product": fig_product,
            "region": fig_region,
        },
    }


# ---------------------------------------
# AGENT 5: REPORT AGENT
# ---------------------------------------
def report_agent(state: AgentState) -> dict:
    a = state["analysis"]
    prompt = (
        "You are an executive Business Intelligence Reporter. "
        "Write a clear, structured business report using ONLY the exact numbers below.\n"
        "Include these sections:\n"
        "1. Executive Summary\n"
        "2. Key KPIs\n"
        "3. SQL Findings\n"
        "4. Possible Business Explanations (clearly label as hypotheses)\n"
        "5. Actionable Recommendations\n\n"
        f"User Question: {state['question']}\n"
        f"KPIs & Analysis: {a}\n"
        f"SQL Query Used: {state['sql_query']}\n"
        f"SQL Results (top rows): {state['sql_results'][:10]}\n"
        f"Research Hypotheses: {state['research']}\n"
    )
    report_text = ask_ai(prompt)
    return {"report": report_text}


# ---------------------------------------
# 6. LANGGRAPH ORCHESTRATOR
# ---------------------------------------
def build_workflow():
    graph = StateGraph(AgentState)
    graph.add_node("research", research_agent)
    graph.add_node("data_analyst", data_analyst_agent)
    graph.add_node("sql", sql_agent)
    graph.add_node("visualization", visualization_agent)
    graph.add_node("report", report_agent)

    graph.add_edge(START, "research")
    graph.add_edge("research", "data_analyst")
    graph.add_edge("data_analyst", "sql")
    graph.add_edge("sql", "visualization")
    graph.add_edge("visualization", "report")
    graph.add_edge("report", END)

    return graph.compile()
