"""
analytics.py - pure-pandas analysis functions for the NOPD Calls-for-Service project.

Used by the Streamlit dashboard (app.py) so every number in the report can be reproduced by
moving a control in the dashboard. No Streamlit or Plotly code lives here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DATA_FILE = "nopd_calls_clean.csv.gz"

DISTRICTS = [f"D{i}" for i in range(1, 9)]
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SHIFT_ORDER = ["Day (06-14)", "Evening (14-22)", "Night (22-06)"]
PRIORITY_ORDER = ["P0 Administrative", "P1 Routine", "P2 Urgent", "P3 Emergency"]
NO_ACTION_CODES = ["GOA", "DUP", "VOI", "CBC"]          # gone on arrival, duplicate, void, cancelled by caller
CAP_OPTIONS = {"4 hours": 240, "8 hours": 480, "24 hours": 1440, "No cap": None}
SHIFT_CHANGE_HOURS = [6, 18]
WAIT_BUCKETS = [-1, 5, 15, 30, 60, 120, 240, 1e9]
WAIT_LABELS = ["<5 min", "5-15", "15-30", "30-60", "1-2 h", "2-4 h", ">4 h"]


# --------------------------------------------------------------------------------------------- loading
def load_data(path: str = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"Zip": str, "Beat": str, "JurisdictionNote": str},
        parse_dates=["TimeCreate", "TimeDispatch", "TimeArrive", "TimeClosed", "date"],
        low_memory=False,
    )
    for c in ["is_weekend", "month_complete", "type_changed", "is_operational", "zip_imputed",
              "outside_orleans", "geo_valid", "resp_outlier"]:
        df[c] = df[c].astype(bool)
    for c in ["Category", "District", "PriorityLabel", "Origin", "DispositionLabel", "Disposition", "shift", "dow",
              "priority_change", "Beat", "Zip", "month"]:
        df[c] = df[c].astype("category")
    # officer-time proxy: minutes on scene, ignoring impossible multi-day values
    df["onscene_capped"] = df["onscene_min"].where(df["onscene_min"] <= 1440)
    return df


# --------------------------------------------------------------------------------------------- response time
def response_frame(df: pd.DataFrame, cap_min: float | None = 1440, citizen_only: bool = True,
                   start: str = "create") -> pd.DataFrame:
    """Rows with a valid response time in column `rt`.
    start='create'   -> call creation to arrival (what the citizen experiences)
    start='dispatch' -> dispatch to arrival (driving time only)."""
    col = "resp_min" if start == "create" else "travel_min"
    out = df[df[col].notna()].copy()
    if citizen_only:
        out = out[out["Origin"] == "Citizen-initiated"]
    if cap_min is not None:
        out = out[out[col] <= cap_min]
    out["rt"] = out[col]
    return out


def summarise_rt(sub: pd.DataFrame, by, stat: str = "median") -> pd.DataFrame:
    g = sub.groupby(by, observed=True)["rt"]
    val = g.quantile(0.9) if stat == "p90" else g.agg(stat)
    return pd.DataFrame({"n": g.size(), "value": val})


def headline_stat(sub: pd.DataFrame, stat: str = "median") -> float:
    if sub.empty:
        return float("nan")
    return float(sub["rt"].quantile(0.9) if stat == "p90" else getattr(sub["rt"], stat)())


# --------------------------------------------------------------------------------------------- demand
def hour_dow_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Average calls per hour-slot per weekday (counts / number of that weekday in the data)."""
    days = df.groupby("dow", observed=True)["date"].nunique()
    m = df.groupby(["dow", "hour"], observed=True).size().unstack(fill_value=0)
    m = m.reindex(DOW_ORDER).reindex(columns=range(24), fill_value=0)
    return m.div(days.reindex(DOW_ORDER), axis=0)


def calls_per_day_by_month(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("month", observed=True).agg(calls=("NOPD_Item", "size"), days=("date", "nunique"))
    g["calls_per_day"] = g["calls"] / g["days"]
    return g.reset_index()


def calls_per_day_by(df: pd.DataFrame, by: str) -> pd.Series:
    days = max(df["date"].nunique(), 1)
    return df.groupby(by, observed=True).size() / days


# --------------------------------------------------------------------------------------------- efficiency
def no_action_rate(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.assign(_na=df["Disposition"].isin(NO_ACTION_CODES).astype(float)).groupby(by, observed=True)["_na"]
    out = pd.DataFrame({"calls": g.size(), "no_action": g.sum()})
    out["no_action_pct"] = out["no_action"] / out["calls"] * 100
    return out


def officer_hours_by_disposition(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("DispositionLabel", observed=True)["onscene_capped"]
    out = pd.DataFrame({"calls": df.groupby("DispositionLabel", observed=True).size(),
                        "officer_hours": g.sum() / 60, "median_onscene_min": g.median()})
    out["share_hours_pct"] = out["officer_hours"] / out["officer_hours"].sum() * 100
    return out.sort_values("officer_hours", ascending=False)


# --------------------------------------------------------------------------------------------- triage
def reclassification(df: pd.DataFrame, by: str = "Category") -> pd.DataFrame:
    d = df.assign(_tc=df["type_changed"].astype(float),
                  _up=(df["priority_change"] == "Upgraded").astype(float),
                  _dn=(df["priority_change"] == "Downgraded").astype(float))
    g = d.groupby(by, observed=True)
    return pd.DataFrame({"calls": g.size(), "type_changed_pct": g["_tc"].mean() * 100,
                         "upgraded_pct": g["_up"].mean() * 100, "downgraded_pct": g["_dn"].mean() * 100})


def triage_matrix(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.crosstab(df["InitialPriorityLevel"], df["PriorityLevel"])
    return m.div(m.sum(axis=1), axis=0) * 100


# --------------------------------------------------------------------------------------------- diagnostics
def queue_vs_travel(df: pd.DataFrame, by: str = "District", cap_min: float | None = 1440) -> pd.DataFrame:
    """Splits citizen waiting time into queue (create->dispatch) and driving (dispatch->arrive)."""
    x = df[(df["Origin"] == "Citizen-initiated") & df["dispatch_delay_min"].notna() & df["travel_min"].notna()]
    if cap_min is not None:
        x = x[x["resp_min"] <= cap_min]
    g = x.groupby(by, observed=True)
    out = pd.DataFrame({"n": g.size(),
                        "queue_median": g["dispatch_delay_min"].median(),
                        "travel_median": g["travel_min"].median(),
                        "queue_mean": g["dispatch_delay_min"].mean(),
                        "travel_mean": g["travel_min"].mean()})
    out["queue_share_of_wait_pct"] = out["queue_mean"] / (out["queue_mean"] + out["travel_mean"]) * 100
    return out


def goa_by_wait(df: pd.DataFrame, by_priority: bool = False, cap_min: float | None = 1440) -> pd.DataFrame:
    sub = response_frame(df[df["is_operational"]], cap_min)
    sub["wait_band"] = pd.cut(sub["rt"], WAIT_BUCKETS, labels=WAIT_LABELS)
    sub["goa"] = (sub["Disposition"] == "GOA").astype(float)
    if by_priority:
        sub = sub[sub["PriorityLevel"].isin([1, 2])]
        return sub.groupby(["PriorityLabel", "wait_band"], observed=True)["goa"].mean().unstack(0) * 100
    g = sub.groupby("wait_band", observed=True)["goa"]
    return pd.DataFrame({"calls": g.size(), "goa_pct": g.mean() * 100})


def shift_change_effect(df: pd.DataFrame, cap_min: float | None = 1440) -> pd.DataFrame:
    """Median response for calls created in the shift-change hours vs all other hours, by priority."""
    sub = response_frame(df[df["is_operational"]], cap_min)
    sub = sub[sub["PriorityLevel"].isin([1, 2])]
    sub["window"] = np.where(sub["hour"].isin(SHIFT_CHANGE_HOURS), "Shift-change hours (06:xx, 18:xx)", "All other hours")
    return sub.groupby(["PriorityLabel", "window"], observed=True)["rt"].agg(["size", "median"]).unstack(1)


# --------------------------------------------------------------------------------------------- sensitivity
BASELINE = dict(exclude_nonop=True, citizen_only=True, cap_min=1440, start="create", stat="median",
                complete_months_only=False, exclude_p0=False, exclude_outside=False)

SCENARIOS = [
    ("S0  Baseline (dashboard default)", {}),
    ("S1  Keep duplicate / void / test records", dict(exclude_nonop=False)),
    ("S2  Include officer-initiated calls (naive)", dict(citizen_only=False)),
    ("S3  Cap response at 4 h", dict(cap_min=240)),
    ("S4  Cap response at 8 h", dict(cap_min=480)),
    ("S5  No cap on response time", dict(cap_min=None)),
    ("S6  Mean instead of median", dict(stat="mean")),
    ("S7  90th percentile instead of median", dict(stat="p90")),
    ("S8  Dispatch-to-arrival (driving) time only", dict(start="dispatch")),
    ("S9  Complete months only (drop 20-day October)", dict(complete_months_only=True)),
    ("S10 Exclude P0 administrative calls", dict(exclude_p0=True)),
    ("S11 Exclude out-of-parish calls", dict(exclude_outside=True)),
]


def run_scenario(df: pd.DataFrame, **overrides) -> dict:
    p = {**BASELINE, **overrides}
    d = df
    if p["exclude_nonop"]:
        d = d[d["is_operational"]]
    if p["complete_months_only"]:
        d = d[d["month_complete"]]
    if p["exclude_p0"]:
        d = d[d["PriorityLevel"] != 0]
    if p["exclude_outside"]:
        d = d[~d["outside_orleans"]]
    sub = response_frame(d, p["cap_min"], p["citizen_only"], p["start"])
    dist = summarise_rt(sub[sub["District"].isin(DISTRICTS)], "District", p["stat"])["value"].reindex(DISTRICTS)
    pri = summarise_rt(sub[sub["PriorityLevel"].isin([0, 1, 2])], "PriorityLabel", p["stat"])["value"]
    pri = pri.reindex(PRIORITY_ORDER[:3])
    return dict(n=len(sub), headline=headline_stat(sub, p["stat"]), by_district=dist, by_priority=pri)


def _priority_order_holds(pri: pd.Series) -> bool:
    """Higher priority level should have a lower (faster) response; only levels present are compared."""
    v = pri.dropna()
    return len(v) >= 2 and bool(v.is_monotonic_decreasing)


def sensitivity_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary, district_values). `summary` answers: does each conclusion survive the change?"""
    base = run_scenario(df)
    rows, dist_rows = [], {}
    for name, ov in SCENARIOS:
        r = run_scenario(df, **ov)
        d = r["by_district"]
        rank_corr = d.rank().corr(base["by_district"].rank())
        rows.append({
            "Scenario": name,
            "Calls used": r["n"],
            "Citywide response (min)": round(r["headline"], 1),
            "Slowest district": f"{d.idxmax()} ({d.max():.0f})",
            "Fastest district": f"{d.idxmin()} ({d.min():.0f})",
            "Slowest / fastest": round(d.max() / d.min(), 2) if d.min() > 0.5 else np.nan,
            "Rank agreement with S0": round(rank_corr, 2),
            "Urgent calls served faster than routine?": "Yes" if _priority_order_holds(r["by_priority"]) else "No",
            "D7 slowest?": "Yes" if d.idxmax() == "D7" else "No",
        })
        dist_rows[name] = d
    return pd.DataFrame(rows), pd.DataFrame(dist_rows).T


# --------------------------------------------------------------------------------------------- executive challenge
def contribution(df: pd.DataFrame, dim: str, measure: str, a_months: list[str], b_months: list[str],
                 cap_min: float | None = 1440) -> pd.DataFrame:
    """Change between period A and B for each group of `dim`.
    measure = 'volume' (calls per day) or 'response' (median citizen response, minutes)."""
    A, B = df[df["month"].astype(str).isin(a_months)], df[df["month"].astype(str).isin(b_months)]
    da, db = max(A["date"].nunique(), 1), max(B["date"].nunique(), 1)
    if measure == "volume":
        a = A.groupby(dim, observed=True).size() / da
        b = B.groupby(dim, observed=True).size() / db
        out = pd.DataFrame({"A": a, "B": b}).fillna(0)
        out["change"] = out["B"] - out["A"]
        tot = out["change"].sum()
        out["share_of_net_change_pct"] = out["change"] / tot * 100 if tot != 0 else np.nan
    else:
        ra, rb = response_frame(A, cap_min), response_frame(B, cap_min)
        a = ra.groupby(dim, observed=True)["rt"].median()
        b = rb.groupby(dim, observed=True)["rt"].median()
        out = pd.DataFrame({"A": a, "B": b})
        out["change"] = out["B"] - out["A"]
        out["share_of_net_change_pct"] = np.nan
    return out


def mix_adjusted_response(df: pd.DataFrame, group: str, level: str, cap_min: float | None = 1440) -> pd.DataFrame:
    """Median response for one group vs all others, WITHIN each priority level.
    Tests whether a group looks slow only because it receives lower-priority work."""
    sub = response_frame(df[df["is_operational"]], cap_min)
    sub = sub[sub["PriorityLevel"].isin([0, 1, 2])]
    rows = []
    for p, g in sub.groupby("PriorityLabel", observed=True):
        mine, rest = g[g[group] == level]["rt"], g[g[group] != level]["rt"]
        rows.append({"Priority": p, f"{level} median": mine.median(), "Rest median": rest.median(),
                     f"{level} calls": len(mine), "Gap (min)": mine.median() - rest.median()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- analytical decision log
# Each entry: what the dashboard showed -> what the analyst changed -> why -> what happened to the conclusion.
DECISION_LOG = [
    dict(ID="D1", Question="Response time",
         What_I_found="Citywide median response looked like 3.5 minutes, and D1, D3 and D8 showed 0 minutes.",
         What_I_changed="Restricted response-time metrics to citizen-initiated calls. 99.6% of officer-initiated calls have a response time of exactly 0 because they are logged when the officer is already on scene.",
         Why="Officer-initiated calls have no waiting citizen, so they are not service delay.",
         Impact="Median moved from 3.5 to 20.2 min; district ranking agreement with the naive version is only 0.46 (Spearman).",
         Dashboard="Sidebar > Analytical assumptions > untick 'Citizen-initiated only' to see the naive version."),
    dict(ID="D2", Question="Call volume",
         What_I_found="17,228 records (6.2%) are duplicates, voids or tests.",
         What_I_changed="Excluded them by default but kept a switch.",
         Why="They are not real demand, but removing data silently is a decision the reader should be able to reverse.",
         Impact="Volume falls 6.2%; response-time conclusions do not move (20.2 min either way).",
         Dashboard="Sidebar > 'Exclude duplicate / void / test calls'."),
    dict(ID="D3", Question="Response time",
         What_I_found="Mean wait is 62 min but the median is 20 min; 26% of citizens wait over an hour and 5.8% over four hours.",
         What_I_changed="Made the median the headline and always show P90 and % over 60 min beside it; added a metric selector.",
         Why="The distribution is heavily right-skewed, so one average hides both the typical and the worst experience.",
         Impact="D7 is slowest under median, mean and P90. D8 is fastest only under the median (the mean puts D2 first, P90 puts D5).",
         Dashboard="Sidebar > 'Response-time statistic'."),
    dict(ID="D4", Question="Trend",
         What_I_found="October looked like a 34% drop in volume.",
         What_I_changed="Switched all trends to calls per day.",
         Why="The data stops on 20 October, so the month has 20 days, not 31.",
         Impact="October runs at 896 calls/day, inside the 849-941 range of other months. There is no drop.",
         Dashboard="Overview > monthly trend."),
    dict(ID="D5", Question="Fairness across districts",
         What_I_found="D7 median wait is 30 min against 12.7 min for D8 (2.4x).",
         What_I_changed="Compared D7 with the rest within each priority level instead of overall.",
         Why="D7 could look slow only because it receives more low-priority work.",
         Impact="The gap persists: routine calls 55 vs 29 min, urgent calls 13.2 vs 9.4 min. It is not a call-mix effect.",
         Dashboard="Response > district x priority heatmap; Executive challenge 1."),
    dict(ID="D6", Question="Where does the delay arise?",
         What_I_found="D7 is slow, but is it distance or queueing?",
         What_I_changed="Split wait into call-to-dispatch (queue) and dispatch-to-arrival (driving).",
         Why="The remedy differs: more units if the queue is the problem, different beat boundaries if travel is.",
         Impact="About 80% of the average wait is queueing. D7 queues 16.3 min against 4.1 min in D8, while median driving time differs by only about 2.5 min.",
         Dashboard="Response > queue versus travel chart; or switch the response definition to 'Dispatch -> arrival'."),
    dict(ID="D7", Question="When are citizens waiting longest?",
         What_I_found="Hourly median wait spikes to 61 min at 06:00 and 79 min at 18:00 against 11-24 min in most other hours.",
         What_I_changed="Split the hourly curve by priority level and by district.",
         Why="To check the spike is a real operational pattern and not one priority, district or month.",
         Impact="Routine calls wait 92 min in those hours versus 29 min otherwise; urgent calls are untouched (9.6 vs 9.8). Present in all 8 districts and all 10 months.",
         Dashboard="Response > hourly chart (filter priority to P1 or P2)."),
    dict(ID="D8", Question="Call growth",
         What_I_found="Calls per day rose 7.0% between Jan-Mar and Jul-Sep.",
         What_I_changed="Split the growth by origin, district and category.",
         Why="Total growth hides who is generating it.",
         Impact="Officer-initiated calls rose 23% (+76/day) while citizen-initiated calls fell 3% (-15/day). No single district explains it (D3 is 40% of the net rise).",
         Dashboard="Executive challenge > contribution tool."),
    dict(ID="D9", Question="Outcomes",
         What_I_found="Share of calls ending 'gone on arrival' climbs from 11% when the wait is under 5 min to 43% when it exceeds 4 h.",
         What_I_changed="Repeated the analysis within each priority level.",
         Why="Priority mix could create the pattern.",
         Impact="It holds for routine calls (4% to 47%) but not for urgent calls. Treat it as an association, not proof that waiting causes abandonment.",
         Dashboard="Efficiency > gone-on-arrival by wait (toggle 'Split by priority level')."),
    dict(ID="D10", Question="Triage quality",
         What_I_found="25% of calls change type after the first assessment; 51% of calls first rated urgent are later rated routine.",
         What_I_changed="Used the final (not initial) type and priority for all analysis, and reported 'Admin, follow-up & other' as a limitation (22% of calls remain 'Complaint other').",
         Why="Initial codes are provisional by design; the final record is closer to what officers handled.",
         Impact="Triage tends to over-prioritise, which dilutes the urgent queue. Category-level findings are less reliable for the 22% unclassified calls.",
         Dashboard="Triage tab."),
]
