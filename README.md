# NOPD Calls for Service 2026 - Streamlit dashboard

## Files
| File | Purpose |
|---|---|
| `app.py` | The dashboard (9 tabs: Overview, Demand, Response time, Efficiency, Triage, Map, Sensitivity, Decision log, Executive challenge) |
| `analytics.py` | All calculations (no UI code). Also holds the analytical decision log |
| `requirements.txt` | Python packages |
| `preprocessing_decision_log.csv` | Optional. If present, shown on the Decision log tab |
| `nopd_calls_clean.csv.gz` | **Not in this folder** - copy it from `2_Cleaned_Data/` (21 MB) |

## Run
```bash
# 1. put nopd_calls_clean.csv.gz next to app.py
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. First load takes about 10-20 seconds (278k rows); the sensitivity tab runs 12 scenarios once and caches them.

## Run in Google Colab (optional)
```python
!pip -q install streamlit plotly
# upload app.py, analytics.py, nopd_calls_clean.csv.gz to /content first
!streamlit run app.py &>/content/log.txt &
!npx localtunnel --port 8501      # open the URL it prints; the password is the output of: !curl ipv4.icanhazip.com
```

## Deploy free (Streamlit Community Cloud)
Push `app.py`, `analytics.py`, `requirements.txt` and `nopd_calls_clean.csv.gz` (21 MB, under GitHub's 100 MB limit) to a GitHub repo, then deploy at share.streamlit.io.

## Controls that drive the sensitivity analysis
Sidebar > *Analytical assumptions*: exclude duplicate/void/test calls, citizen-initiated only, response-time cap, statistic (median / mean / P90), response definition (call->arrival or dispatch->arrival). Every row of the Sensitivity tab can be reproduced by setting these controls by hand.
