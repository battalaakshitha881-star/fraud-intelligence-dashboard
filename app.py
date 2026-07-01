import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(
    page_title="Fraud Intelligence Dashboard",
    page_icon="🔍",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Grotesk:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0D1117;
    color: #E6EDF3;
}

.main { background-color: #0D1117; }

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: #E6EDF3;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-size: 1rem;
    color: #8B949E;
    margin-bottom: 2rem;
}

.kpi-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 12px;
    padding: 1.4rem 1.2rem;
    text-align: center;
}

.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8B949E;
    margin-bottom: 0.5rem;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #E6EDF3;
    line-height: 1.1;
}

.kpi-value.danger { color: #FF6B6B; }
.kpi-value.warning { color: #FFA657; }
.kpi-value.safe { color: #3FB950; }
.kpi-value.info { color: #79C0FF; }

.kpi-delta {
    font-size: 0.78rem;
    color: #8B949E;
    margin-top: 0.3rem;
}

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #E6EDF3;
    margin-bottom: 1rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #21262D;
}

.insight-box {
    background: #161B22;
    border-left: 3px solid #FF6B6B;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    font-size: 0.9rem;
    color: #C9D1D9;
    line-height: 1.6;
}

.insight-box.info { border-left-color: #79C0FF; }
.insight-box.warning { border-left-color: #FFA657; }
.insight-box.good { border-left-color: #3FB950; }

.tag {
    display: inline-block;
    background: #21262D;
    color: #8B949E;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    margin-bottom: 0.4rem;
}

hr { border-color: #21262D; }

.stMetric { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["Hour"] = (df["Time"] // 3600 % 24).astype(int)
    df["Amount_Bin"] = pd.cut(df["Amount"], bins=[0, 10, 50, 100, 500, 1000, df["Amount"].max()],
                               labels=["<$10", "$10-50", "$50-100", "$100-500", "$500-1K", ">$1K"])
    return df

uploaded_file = st.sidebar.file_uploader(
    "Upload creditcard.csv",
    type=["csv"],
    help="Download from: kaggle.com/datasets/mlg-ulb/creditcardfraud"
)

if uploaded_file is None:
    st.markdown("""
    <div style='text-align:center; padding: 4rem 2rem;'>
        <div style='font-family:Space Grotesk; font-size:1.5rem; color:#E6EDF3; margin-bottom:1rem;'>
            Upload your dataset to begin
        </div>
        <div style='color:#8B949E; font-size:0.95rem; line-height:1.8;'>
            1. Download <b style='color:#79C0FF;'>creditcard.csv</b> from 
            <a href='https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud' target='_blank' 
            style='color:#79C0FF;'>Kaggle Credit Card Fraud Detection</a><br>
            2. Use the <b style='color:#79C0FF;'>Upload creditcard.csv</b> button in the left sidebar
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

df = load_data(uploaded_file)

fraud = df[df["Class"] == 1]
legit = df[df["Class"] == 0]

# ── KPI Calculations ──────────────────────────────────────────────────────────
total_txn         = len(df)
fraud_count       = len(fraud)
legit_count       = len(legit)
fraud_rate        = round(fraud["Class"].sum() / total_txn * 100, 3)
avg_amount        = round(df["Amount"].mean(), 2)
avg_fraud_amt     = round(fraud["Amount"].mean(), 2)
avg_legit_amt     = round(legit["Amount"].mean(), 2)
high_value_fraud  = len(fraud[fraud["Amount"] > 1000])
fraud_amt_pct     = round(fraud["Amount"].sum() / df["Amount"].sum() * 100, 2)
peak_fraud_hour   = fraud.groupby("Hour").size().idxmax()
total_fraud_loss  = round(fraud["Amount"].sum(), 2)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Fraud Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Credit Card Transaction Analysis - 284,807 transactions over 48 hours</div>', unsafe_allow_html=True)

# ── KPI CARDS ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Fraud Rate</div>
        <div class="kpi-value danger">{fraud_rate}%</div>
        <div class="kpi-delta">{fraud_count:,} of {total_txn:,} transactions</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Fraud Loss</div>
        <div class="kpi-value warning">${total_fraud_loss:,.0f}</div>
        <div class="kpi-delta">{fraud_amt_pct}% of total volume</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Avg Fraud Amount</div>
        <div class="kpi-value info">${avg_fraud_amt}</div>
        <div class="kpi-delta">vs ${avg_legit_amt} legit avg</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">High-Value Fraud</div>
        <div class="kpi-value danger">{high_value_fraud}</div>
        <div class="kpi-delta">transactions above $1,000</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

c5, c6, c7, c8 = st.columns(4)

with c5:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Transactions</div>
        <div class="kpi-value safe">{total_txn:,}</div>
        <div class="kpi-delta">over 48-hour window</div>
    </div>""", unsafe_allow_html=True)

with c6:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Legit Transactions</div>
        <div class="kpi-value safe">{legit_count:,}</div>
        <div class="kpi-delta">{round(legit_count/total_txn*100,2)}% of all transactions</div>
    </div>""", unsafe_allow_html=True)

with c7:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Avg Transaction Amount</div>
        <div class="kpi-value info">${avg_amount}</div>
        <div class="kpi-delta">across all transactions</div>
    </div>""", unsafe_allow_html=True)

with c8:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Peak Fraud Hour</div>
        <div class="kpi-value warning">{peak_fraud_hour}:00</div>
        <div class="kpi-delta">highest fraud concentration</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── CHARTS ROW 1 ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 2])

PLOT_BG  = "#0D1117"
PAPER_BG = "#0D1117"
GRID_COL = "#21262D"
TEXT_COL = "#8B949E"

def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(family="Space Grotesk", size=14, color="#E6EDF3")),
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        font=dict(family="Inter", color=TEXT_COL),
        xaxis=dict(gridcolor=GRID_COL, showline=False, zeroline=False),
        yaxis=dict(gridcolor=GRID_COL, showline=False, zeroline=False),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#C9D1D9"))
    )

with col1:
    st.markdown('<div class="section-title">Transaction Breakdown</div>', unsafe_allow_html=True)
    pie_fig = go.Figure(go.Pie(
        labels=["Legitimate", "Fraudulent"],
        values=[legit_count, fraud_count],
        hole=0.65,
        marker=dict(colors=["#3FB950", "#FF6B6B"], line=dict(color=PLOT_BG, width=3)),
        textinfo="percent",
        textfont=dict(family="Space Grotesk", size=13, color="#E6EDF3"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>"
    ))
    pie_fig.update_layout(**base_layout())
    pie_fig.add_annotation(text=f"<b>{fraud_rate}%</b><br>fraud", x=0.5, y=0.5,
                           font=dict(size=16, family="Space Grotesk", color="#FF6B6B"),
                           showarrow=False, align="center")
    st.plotly_chart(pie_fig, use_container_width=True)

with col2:
    st.markdown('<div class="section-title">Fraud by Hour of Day</div>', unsafe_allow_html=True)
    hourly = fraud.groupby("Hour").size().reset_index(name="count")
    all_hours = pd.DataFrame({"Hour": range(24)})
    hourly = all_hours.merge(hourly, on="Hour", how="left").fillna(0)

    bar_fig = go.Figure(go.Bar(
        x=hourly["Hour"], y=hourly["count"],
        marker=dict(
            color=hourly["count"],
            colorscale=[[0, "#21262D"], [0.5, "#FFA657"], [1.0, "#FF6B6B"]],
            showscale=False
        ),
        hovertemplate="Hour %{x}:00<br>Fraud cases: %{y}<extra></extra>"
    ))
    bar_fig.update_layout(**base_layout(), xaxis_title="Hour of Day", yaxis_title="Fraud Count")
    bar_fig.update_xaxes(tickvals=list(range(0, 24, 2)),
                          ticktext=[f"{h}:00" for h in range(0, 24, 2)])
    st.plotly_chart(bar_fig, use_container_width=True)

# ── CHARTS ROW 2 ─────────────────────────────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.markdown('<div class="section-title">Amount Distribution - Fraud vs Legit</div>', unsafe_allow_html=True)
    box_fig = go.Figure()
    box_fig.add_trace(go.Box(
        y=legit["Amount"].clip(upper=500), name="Legitimate",
        marker_color="#3FB950", line_color="#3FB950",
        boxmean=True, fillcolor="rgba(63,185,80,0.15)"
    ))
    box_fig.add_trace(go.Box(
        y=fraud["Amount"].clip(upper=500), name="Fraudulent",
        marker_color="#FF6B6B", line_color="#FF6B6B",
        boxmean=True, fillcolor="rgba(255,107,107,0.15)"
    ))
    box_fig.update_layout(**base_layout(), yaxis_title="Amount ($) - capped at $500")
    st.plotly_chart(box_fig, use_container_width=True)

with col4:
    st.markdown('<div class="section-title">Fraud by Transaction Amount Range</div>', unsafe_allow_html=True)
    bin_fraud = fraud.groupby("Amount_Bin", observed=True).size().reset_index(name="Fraud Cases")
    bin_legit = legit.groupby("Amount_Bin", observed=True).size().reset_index(name="Legit Cases")
    bin_merged = bin_fraud.merge(bin_legit, on="Amount_Bin")
    bin_merged["Fraud Rate (%)"] = round(
        bin_merged["Fraud Cases"] / (bin_merged["Fraud Cases"] + bin_merged["Legit Cases"]) * 100, 2
    )
    area_fig = go.Figure(go.Bar(
        x=bin_merged["Amount_Bin"].astype(str),
        y=bin_merged["Fraud Rate (%)"],
        marker_color="#FFA657",
        hovertemplate="%{x}<br>Fraud Rate: %{y}%<extra></extra>"
    ))
    area_fig.update_layout(**base_layout(), xaxis_title="Amount Range", yaxis_title="Fraud Rate (%)")
    st.plotly_chart(area_fig, use_container_width=True)

# ── TRANSACTION VOLUME OVER TIME ──────────────────────────────────────────────
st.markdown('<div class="section-title">Transaction Volume Over Time (per Hour Bucket)</div>', unsafe_allow_html=True)
df["TimeHour"] = (df["Time"] // 3600).astype(int)
vol = df.groupby(["TimeHour", "Class"]).size().reset_index(name="count")
vol["Type"] = vol["Class"].map({0: "Legitimate", 1: "Fraudulent"})

line_fig = px.line(vol, x="TimeHour", y="count", color="Type",
                   color_discrete_map={"Legitimate": "#3FB950", "Fraudulent": "#FF6B6B"})
line_fig.update_traces(line_width=2)
line_fig.update_layout(**base_layout(), xaxis_title="Hours since start", yaxis_title="Transaction Count")
st.plotly_chart(line_fig, use_container_width=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── INSIGHTS ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Key Insights</div>', unsafe_allow_html=True)

i1, i2 = st.columns(2)

with i1:
    st.markdown("""
    <div class="tag">Fraud Rate</div>
    <div class="insight-box">
    At <b>0.173%</b>, the fraud rate is extremely low by volume — but the financial impact is disproportionate.
    Only 492 transactions are fraudulent, yet they account for <b>0.24% of total transaction value</b>, 
    highlighting that fraud cases cluster around higher amounts than typical purchases.
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="tag">Amount Pattern</div>
    <div class="insight-box warning">
    Fraudulent transactions average <b>$122.21</b> vs <b>$88.29</b> for legitimate ones — a 38.5% premium.
    This suggests fraudsters target mid-to-high value transactions rather than micro-transactions,
    likely to maximize gain while staying below high-value alert thresholds.
    </div>""", unsafe_allow_html=True)

with i2:
    st.markdown(f"""
    <div class="tag">Time Pattern</div>
    <div class="insight-box info">
    Peak fraud activity occurs at <b>hour {peak_fraud_hour}:00</b>. Fraud attempts are not uniformly distributed
    across the day - they spike in specific windows, which is a strong signal for time-based
    anomaly detection rules in a production fraud system.
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="tag">High-Value Risk</div>
    <div class="insight-box">
    Only <b>9 fraud transactions</b> exceeded $1,000 — yet these alone represent outsized loss.
    This indicates that while most fraud is opportunistic (low-mid value), a small subset
    of sophisticated attacks target premium transactions and deserve a separate detection model.
    </div>""", unsafe_allow_html=True)

# ── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; color:#484F58; font-size:0.78rem; padding:1rem 0;'>
    Built by Akshitha Battala - KPI Analysis Case Study - Data: Kaggle Credit Card Fraud Detection
</div>
""", unsafe_allow_html=True)
