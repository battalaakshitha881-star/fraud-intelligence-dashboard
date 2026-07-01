# ðŸ” Fraud Intelligence Dashboard

A KPI Analysis Case Study analyzing **284,807 real credit card transactions** to detect fraud patterns, built with Python, Streamlit, and Plotly.

**Live App:** [fraud-intelligence.streamlit.app](https://fraud-intelligence.streamlit.app)

---

## ðŸ“Š KPIs Tracked

| KPI | Value |
|-----|-------|
| Fraud Rate | 0.173% |
| Total Fraud Loss | $60,128 |
| Avg Fraud Amount | $122.21 |
| Avg Legit Amount | $88.29 |
| High-Value Fraud (>$1K) | 9 transactions |
| Total Transactions | 284,807 |
| Peak Fraud Hour | 2:00 AM |
| Fraud Amount % of Total Volume | 0.24% |

---

## ðŸ“ˆ Charts

- Transaction Breakdown (Donut Chart)
- Fraud by Hour of Day (Bar Chart)
- Amount Distribution - Fraud vs Legit (Box Plot)
- Fraud Rate by Transaction Amount Range (Bar Chart)
- Transaction Volume Over Time (Line Chart)

---

## ðŸ’¡ Key Insights

- At 0.173% fraud rate, only 492 transactions are fraudulent - but their financial impact is disproportionate
- Fraudulent transactions average **38.5% higher** than legitimate ones ($122 vs $88), suggesting fraudsters target mid-to-high value amounts
- Peak fraud activity at **2:00 AM** - a strong signal for time-based anomaly detection rules
- Only 9 fraud cases exceed $1,000 but represent outsized loss - suggesting a separate high-value detection model is needed

---

## ðŸ› ï¸ Tech Stack

- Python, Pandas
- Streamlit
- Plotly

---

## ðŸš€ Run Locally

```bash
git clone https://github.com/battalaakshitha881-star/fraud-intelligence-dashboard.git
cd fraud-intelligence-dashboard
pip install -r requirements.txt
streamlit run app.py
```

Then upload `creditcard.csv` from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) via the sidebar.

---

## ðŸ“ Dataset

- Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions over 48 hours
- Features: Time, Amount, Class (0=legit, 1=fraud), V1-V28 (PCA-anonymized)

---

Built by **Akshitha Battala** - KPI Analysis Case Study
