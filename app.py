"""
NOPD Calls for Service 2026 - interactive business dashboard (Streamlit).

Run:   pip install -r requirements.txt
       streamlit run app.py
Needs: nopd_calls_clean.csv.gz (produced by the Colab notebook) in the same folder as this file.
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import analytics as A

st.set_page_config(page_title="NOPD Calls for Service 2026", page_icon="🚓", layout="wide")

STAT_MAP = {"Median": "median", "Mean": "mean", "90th percentile": "p90"}
START_MAP = {"Call created -> officer arrives": "create", "Dispatch -> officer arrives (driving only)": "dispatch"}
COLORS = {"Citizen-initiated": "#2b6cb0", "Officer-initiated": "#dd6b20"}

# Streamlit >= 1.50 replaces use_container_width=True with width="stretch"; support both.
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
_STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}


def show(fig, target=st):
    """Draw a Plotly figure with consistent margins in `target` (st or a column)."""
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    target.plotly_chart(fig, **_STRETCH)


def plot(fig):
    fig.update_layout(legend_title_text="")
    show(fig)


def table(data, **kw):
    st.dataframe(data, **_STRETCH, **kw)


def insight(text: str):
    st.info(text, icon="💡")


# ------------------------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading cleaned data ...")
def get_data() -> pd.DataFrame:
    return A.load_data(A.DATA_FILE)


@st.cache_data(show_spinner="Running 12 sensitivity scenarios ...")
def get_sensitivity(_df: pd.DataFrame):
    return A.sensitivity_table(_df)


if not os.path.exists(A.DATA_FILE):
    st.error(f"`{A.DATA_FILE}` not found. Run the Colab pre-processing notebook, download the file and place it "
             "in the same folder as app.py.")
    st.stop()

df = get_data()

# ------------------------------------------------------------------------------------------- sidebar
st.sidebar.title("🚓 Filters")
d_min, d_max = df["date"].min().date(), df["date"].max().date()
dr = st.sidebar.date_input("Date range", (d_min, d_max), min_value=d_min, max_value=d_max)
d0, d1 = (dr[0], dr[1]) if isinstance(dr, (tuple, list)) and len(dr) == 2 else (d_min, d_max)

districts = st.sidebar.multiselect("Police district", A.DISTRICTS + ["Unknown"], default=A.DISTRICTS + ["Unknown"])
cats = sorted(df["Category"].dropna().unique())
sel_cats = st.sidebar.multiselect("Call category", cats, default=cats)
sel_pri = st.sidebar.multiselect("Priority level", A.PRIORITY_ORDER, default=A.PRIORITY_ORDER)
origin = st.sidebar.radio("Call origin (volume views)", ["All", "Citizen-initiated", "Officer-initiated"])

with st.sidebar.expander("⚙️ Analytical assumptions", expanded=True):
    excl_nonop = st.checkbox("Exclude duplicate / void / test calls", True,
                             help="6.2% of records. Switch off to test sensitivity (Decision D2).")
    citizen_only = st.checkbox("Citizen-initiated only (response metrics)", True,
                               help="Officer-initiated calls have a response time of 0 by construction (Decision D1).")
    cap_label = st.selectbox("Cap on response time", list(A.CAP_OPTIONS), index=2)
    stat_label = st.selectbox("Response-time statistic", list(STAT_MAP), index=0)
    start_label = st.selectbox("Response-time definition", list(START_MAP), index=0)
    sla = st.slider("Urgent-call target (minutes)", 5, 30, 15)

cap = A.CAP_OPTIONS[cap_label]
stat = STAT_MAP[stat_label]
start = START_MAP[start_label]

# ------------------------------------------------------------------------------------------- filtering
f = df[(df["date"] >= pd.Timestamp(d0)) & (df["date"] <= pd.Timestamp(d1))]
if excl_nonop:
    f = f[f["is_operational"]]
f = f[f["District"].isin(districts) & f["Category"].isin(sel_cats) & f["PriorityLabel"].isin(sel_pri)]
if origin != "All":
    f = f[f["Origin"] == origin]
if f.empty:
    st.warning("No calls match the current filters.")
    st.stop()

rf = A.response_frame(f, cap, citizen_only, start)
n_days = max(f["date"].nunique(), 1)

# ------------------------------------------------------------------------------------------- header + KPIs
st.title("NOPD Calls for Service 2026 - Operations Dashboard")
st.caption("City of New Orleans open data - 1 Jan to 20 Oct 2026. Built for the Superintendent's operations team: "
           "where does demand fall, how long do citizens wait, and where is capacity wasted?")

k = st.columns(6)
k[0].metric("Calls", f"{len(f):,}")
k[1].metric("Calls per day", f"{len(f) / n_days:,.0f}")
k[2].metric(f"{stat_label} response (min)", f"{A.headline_stat(rf, stat):.1f}" if len(rf) else "n/a")
k[3].metric("Wait over 60 min", f"{(rf['rt'] > 60).mean() * 100:.0f}%" if len(rf) else "n/a")
k[4].metric("No-action outcomes", f"{f['Disposition'].isin(A.NO_ACTION_CODES).mean() * 100:.1f}%",
            help="Gone on arrival + duplicate + void + cancelled by caller")
k[5].metric("Re-classified after first triage", f"{f['type_changed'].mean() * 100:.0f}%")

tabs = st.tabs(["📊 Overview", "🕒 Demand", "⏱️ Response time", "♻️ Efficiency", "🧭 Triage", "🗺️ Map",
                "🧪 Sensitivity", "📝 Decision log", "🎯 Executive challenge"])

# =========================================================================================== OVERVIEW
with tabs[0]:
    c1, c2 = st.columns(2)
    m = f.groupby(["month", "Origin"], observed=True).agg(calls=("NOPD_Item", "size"), days=("date", "nunique")).reset_index()
    m["calls_per_day"] = m["calls"] / m["days"]
    fig = px.bar(m, x="month", y="calls_per_day", color="Origin", color_discrete_map=COLORS,
                 title="Calls per day by month (rate, not count - October has only 20 days)",
                 labels={"calls_per_day": "Calls per day", "month": ""})
    show(fig.update_layout(legend_title_text=""), c1)
    cat = (f.groupby("Category", observed=True).size() / n_days).sort_values().reset_index(name="calls_per_day")
    fig = px.bar(cat, x="calls_per_day", y="Category", orientation="h", title="Average calls per day by category",
                 labels={"calls_per_day": "Calls per day", "Category": ""}, color_discrete_sequence=["#2b6cb0"])
    show(fig, c2)
    insight("Total volume rose ~7% from Jan-Mar to Jul-Sep, but the rise is entirely officer-initiated work; "
            "citizen-initiated calls fell ~3%. See the Executive challenge tab for the decomposition.")

# =========================================================================================== DEMAND
with tabs[1]:
    st.subheader("Where and when is demand concentrated?")
    c1, c2 = st.columns([3, 2])
    mat = A.hour_dow_matrix(f)
    fig = px.imshow(mat, aspect="auto", color_continuous_scale="YlOrRd",
                    labels=dict(x="Hour of day", y="", color="Calls per hour"),
                    title="Average calls per hour, by weekday and hour")
    show(fig, c1)
    d = f.groupby(["District", "Origin"], observed=True).size().div(n_days).reset_index(name="calls_per_day")
    fig = px.bar(d, x="District", y="calls_per_day", color="Origin", color_discrete_map=COLORS,
                 category_orders={"District": A.DISTRICTS + ["Unknown"]}, title="Calls per day by district",
                 labels={"calls_per_day": "Calls per day"})
    show(fig.update_layout(legend_title_text=""), c2)

    h = f.groupby(["hour", "Origin"], observed=True).size().div(n_days).reset_index(name="calls_per_day")
    fig = px.line(h, x="hour", y="calls_per_day", color="Origin", color_discrete_map=COLORS, markers=True,
                  title="Calls per hour of day: citizens call in daytime, officers fill the night",
                  labels={"calls_per_day": "Calls per day", "hour": "Hour of day"})
    plot(fig)
    sh = pd.crosstab(f["District"], f["shift"], normalize="index").reindex(A.DISTRICTS).mul(100).round(1)
    st.caption("Share of each district's calls by shift (%)")
    table(sh[[c for c in A.SHIFT_ORDER if c in sh.columns]])
    insight("Citizen demand peaks at 15:00-17:00 (about 30 calls/hour) and bottoms out at 03:00-05:00 (about 10). "
            "D3 has the most calls per day, but 57% are officer-initiated; D7 and D6 are the most citizen-driven districts.")

# =========================================================================================== RESPONSE
with tabs[2]:
    st.subheader("How long do citizens wait, and is it fair?")
    if not citizen_only:
        st.warning("You have included officer-initiated calls. Their response time is 0 by construction, so every "
                   "figure on this tab is understated (Decision D1).")
    if rf.empty:
        st.warning("No calls with a valid response time under the current filters.")
    else:
        c1, c2 = st.columns(2)
        pr = A.summarise_rt(rf[rf["PriorityLevel"].isin([0, 1, 2, 3])], "PriorityLabel", stat).reset_index()
        pr["PriorityLabel"] = pd.Categorical(pr["PriorityLabel"].astype(str), A.PRIORITY_ORDER, ordered=True)
        pr = pr.sort_values("PriorityLabel")
        fig = px.bar(pr, x="PriorityLabel", y="value", text=pr["value"].round(1),
                     title=f"{stat_label} response (min) by priority", labels={"value": "Minutes", "PriorityLabel": ""},
                     color_discrete_sequence=["#2b6cb0"])
        show(fig, c1)
        dr_ = A.summarise_rt(rf[rf["District"].isin(A.DISTRICTS)], "District", stat).reindex(A.DISTRICTS).reset_index()
        dr_["colour"] = np.where(dr_["value"] == dr_["value"].max(), "Slowest",
                                 np.where(dr_["value"] == dr_["value"].min(), "Fastest", "Other"))
        fig = px.bar(dr_, x="District", y="value", color="colour", text=dr_["value"].round(1),
                     color_discrete_map={"Slowest": "#c53030", "Fastest": "#2f855a", "Other": "#718096"},
                     title=f"{stat_label} response (min) by district", labels={"value": "Minutes"})
        show(fig.update_layout(legend_title_text=""), c2)

        # hourly curve split by priority
        hp = rf[rf["PriorityLevel"].isin([1, 2])]
        hh = A.summarise_rt(hp, ["hour", "PriorityLabel"], stat).reset_index()
        fig = px.line(hh, x="hour", y="value", color="PriorityLabel", markers=True,
                      color_discrete_map={"P1 Routine": "#dd6b20", "P2 Urgent": "#c53030"},
                      title=f"{stat_label} response by hour the call was created - note the spikes at 06:00 and 18:00",
                      labels={"value": "Minutes", "hour": "Hour call created"})
        for x in A.SHIFT_CHANGE_HOURS:
            fig.add_vrect(x0=x - 0.5, x1=x + 0.5, fillcolor="grey", opacity=0.15, line_width=0)
        plot(fig)

        c1, c2 = st.columns(2)
        qt = A.queue_vs_travel(f[f["District"].isin(A.DISTRICTS)], "District", cap).reindex(A.DISTRICTS).reset_index()
        q = qt.melt(id_vars="District", value_vars=["queue_median", "travel_median"], var_name="Stage", value_name="Minutes")
        q["Stage"] = q["Stage"].map({"queue_median": "Waiting for a unit (call -> dispatch)",
                                     "travel_median": "Driving (dispatch -> arrival)"})
        fig = px.bar(q, x="District", y="Minutes", color="Stage", barmode="group",
                     color_discrete_sequence=["#dd6b20", "#2b6cb0"], title="Where is the time lost? Median minutes by stage")
        show(fig.update_layout(legend_title_text="", legend=dict(orientation="h", y=-0.2)), c1)
        hm = A.summarise_rt(rf[rf["District"].isin(A.DISTRICTS) & rf["PriorityLevel"].isin([0, 1, 2])],
                            ["District", "PriorityLabel"], stat)["value"].unstack()
        hm = hm.reindex(A.DISTRICTS)[[c for c in A.PRIORITY_ORDER if c in hm.columns]]
        fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn_r",
                        title=f"{stat_label} response (min): district x priority", labels=dict(color="Min"))
        show(fig, c2)

        c1, c2 = st.columns(2)
        fig = px.histogram(rf[rf["rt"] <= 240], x="rt", nbins=48,
                           title="Distribution of response time (capped at 4 h for display)",
                           labels={"rt": "Minutes"}, color_discrete_sequence=["#2b6cb0"])
        show(fig, c1)
        u = rf[(rf["PriorityLevel"] == 2) & rf["District"].isin(A.DISTRICTS)]
        if len(u):
            s = u.assign(_ok=(u["rt"] <= sla).astype(float)).groupby("District", observed=True)["_ok"].mean().mul(100)
            s = s.reindex(A.DISTRICTS).reset_index(name="pct")
            fig = px.bar(s, x="District", y="pct", text=s["pct"].round(0), title=f"% of urgent (P2) calls reached within {sla} min",
                         labels={"pct": "%"}, color_discrete_sequence=["#2f855a"])
            fig.update_yaxes(range=[0, 100])
            show(fig, c2)
        insight("D7 is the slowest district under every definition except driving-time-only, which points to a queueing "
                "(unit-availability) problem rather than distance. Routine calls created at 06:xx or 18:xx wait ~3x longer; "
                "urgent calls are protected.")

# =========================================================================================== EFFICIENCY
with tabs[3]:
    st.subheader("How much capacity goes to calls that produce no police action?")
    c1, c2 = st.columns(2)
    cit_f = f[f["Origin"] == "Citizen-initiated"]
    if len(cit_f):
        na = A.no_action_rate(cit_f, "Category").sort_values("no_action_pct")
        fig = px.bar(na.reset_index(), x="no_action_pct", y="Category", orientation="h", text=na["no_action_pct"].round(1).values,
                     title="No-action outcomes by category (% of citizen calls)", labels={"no_action_pct": "%", "Category": ""},
                     color_discrete_sequence=["#c53030"])
        show(fig, c1)
    else:
        c1.info("No citizen-initiated calls in the current selection.")
    oh = A.officer_hours_by_disposition(f).reset_index().head(6)
    fig = px.bar(oh, x="DispositionLabel", y="officer_hours", text=oh["share_hours_pct"].round(0).astype(int).astype(str) + "%",
                 title="Officer hours (arrival -> closed) by outcome", labels={"officer_hours": "Hours", "DispositionLabel": ""},
                 color_discrete_sequence=["#2b6cb0"])
    show(fig, c2)

    by_pri = st.toggle("Split by priority level", False)
    if by_pri:
        g = A.goa_by_wait(f, True, cap).reset_index()
        g = g.melt(id_vars="wait_band", var_name="Priority", value_name="goa_pct")
        fig = px.line(g, x="wait_band", y="goa_pct", color="Priority", markers=True,
                      title="Gone-on-arrival rate by how long the citizen waited",
                      labels={"goa_pct": "% gone on arrival", "wait_band": "Wait"})
    else:
        g = A.goa_by_wait(f, False, cap).reset_index()
        fig = px.line(g, x="wait_band", y="goa_pct", markers=True, title="Gone-on-arrival rate by how long the citizen waited",
                      labels={"goa_pct": "% gone on arrival", "wait_band": "Wait"}, color_discrete_sequence=["#c53030"])
    plot(fig)
    insight("About 1 in 5 citizen calls ends in no action. 'Gone on arrival' rises from 11% (wait under 5 min) to 43% (over 4 h) - "
            "strong within routine calls, absent for urgent ones. This is an association: some calls are simply short-lived. "
            "Report-to-follow work uses ~41% of officer hours on 21% of calls.")

# =========================================================================================== TRIAGE
with tabs[4]:
    st.subheader("How accurate is the first triage?")
    c1, c2 = st.columns(2)
    rc = A.reclassification(f, "Category").reset_index().melt(
        id_vars=["Category", "calls"], value_vars=["type_changed_pct", "upgraded_pct", "downgraded_pct"],
        var_name="Measure", value_name="pct")
    rc["Measure"] = rc["Measure"].map({"type_changed_pct": "Type changed", "upgraded_pct": "Priority upgraded",
                                       "downgraded_pct": "Priority downgraded"})
    fig = px.bar(rc, y="Category", x="pct", color="Measure", barmode="group", orientation="h",
                 title="Re-classification after first triage (% of calls, by final category)", labels={"pct": "%", "Category": ""})
    show(fig.update_layout(legend_title_text="", legend=dict(orientation="h", y=-0.2)), c1)
    tm = A.triage_matrix(f).round(1)
    tm.index = [f"Initial P{int(i)}" for i in tm.index]
    tm.columns = [f"Final P{int(c)}" for c in tm.columns]
    fig = px.imshow(tm, text_auto=".0f", color_continuous_scale="Blues", aspect="auto",
                    title="Where do calls end up? (% of each initial priority)")
    show(fig, c2)
    top = A.reclassification(f, "InitialTypeText").sort_values("calls", ascending=False).head(10).round(1)
    st.caption("Ten most common initial call types and how often they change")
    table(top)
    insight("About half of calls first rated urgent (P2) are later downgraded to routine, and 'Complaint other' is the final "
            "label for 22% of calls. Better call-taker scripts would sharpen both resourcing and reporting.")

# =========================================================================================== MAP
with tabs[5]:
    st.subheader("Where are the calls?")
    mode = st.radio("Colour by", ["Category", "Response time (min)", "Priority"], horizontal=True)
    npts = st.slider("Maximum points drawn", 2000, 40000, 15000, step=1000)
    base_df = rf if mode == "Response time (min)" else f
    g = base_df[base_df["geo_valid"]]
    st.caption(f"{len(g):,} mappable calls ({g.shape[0] / max(len(base_df), 1) * 100:.0f}% of the selection); "
               f"up to {npts:,} sampled. Calls without valid coordinates (5%) are omitted, never guessed.")
    if len(g):
        g = g.sample(min(npts, len(g)), random_state=1).copy()
        g["Category"] = g["Category"].astype(str)
        g["PriorityLabel"] = g["PriorityLabel"].astype(str)
        g["District"] = g["District"].astype(str)
        kw = dict(lat="lat", lon="lon", zoom=10.3, height=620, opacity=0.55,
                  hover_data={"TypeText": True, "District": True, "lat": False, "lon": False})
        fn = getattr(px, "scatter_map", None) or px.scatter_mapbox          # name changed in Plotly 5.24
        if mode == "Response time (min)":
            g["Minutes"] = g["rt"].clip(upper=120)
            fig = fn(g, color="Minutes", color_continuous_scale="RdYlGn_r", **kw)
        else:
            fig = fn(g, color="Category" if mode == "Category" else "PriorityLabel", **kw)
        if hasattr(px, "scatter_map"):
            fig.update_layout(map_style="open-street-map")
        else:
            fig.update_layout(mapbox_style="open-street-map")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, **_STRETCH)

# =========================================================================================== SENSITIVITY
with tabs[6]:
    st.subheader("Do the conclusions survive different assumptions?")
    st.write("Each row re-runs the response-time analysis on the **full dataset** with one assumption changed. "
             "The question is not 'did the number move?' but 'did the *conclusion* move?'")
    summary, dvals = get_sensitivity(df)
    table(summary, hide_index=True)
    st.download_button("Download table (CSV)", summary.to_csv(index=False).encode(), "sensitivity_summary.csv", "text/csv")
    fig = px.imshow(dvals.round(1), text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn_r",
                    title="District response time (minutes) under each scenario", labels=dict(color="Min"))
    plot(fig)
    robust = (summary["D7 slowest?"] == "Yes").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Scenarios where D7 is slowest", f"{robust} of {len(summary)}")
    c2.metric("Scenarios where urgent beats routine", f"{(summary['Urgent calls served faster than routine?'] == 'Yes').sum()} of {len(summary)}")
    c3.metric("Lowest rank agreement with baseline", f"{summary['Rank agreement with S0'].min():.2f}")
    st.markdown(
        "**Reading the table.** *Robust:* D7 is the slowest district and urgent calls are served faster than routine ones in "
        "every scenario except two. *Fragile:* which district is fastest depends on the statistic (median -> D8, mean -> D2, P90 -> D5); "
        "the 4 h cap compresses the gap from 2.4x to 2.1x. *Breaks completely:* including officer-initiated calls (S2) cuts the "
        "citywide median to 3.5 min. *Informative exception:* with driving time only (S8) D7 is no longer slowest - the delay is "
        "in the queue, not on the road.")

# =========================================================================================== DECISION LOG
with tabs[7]:
    st.subheader("Analytical decision log")
    st.caption("What I found -> What I changed -> why -> what happened to the conclusion.")
    log = pd.DataFrame(A.DECISION_LOG).rename(columns={"What_I_found": "What I found", "What_I_changed": "What I changed"})
    table(log, hide_index=True)
    st.download_button("Download analytical decision log (CSV)", log.to_csv(index=False).encode(), "analytical_decision_log.csv", "text/csv")
    if os.path.exists("preprocessing_decision_log.csv"):
        st.subheader("Pre-processing decision log (from the Colab notebook)")
        pre = pd.read_csv("preprocessing_decision_log.csv").rename(columns=lambda c: c.replace("_", " "))
        table(pre, hide_index=True)

# =========================================================================================== EXECUTIVE CHALLENGE
with tabs[8]:
    st.subheader("Executive challenge - test a management belief")
    st.write("Pick a measure, a dimension and two periods. The tool shows which group drives the change and "
             "re-tests the conclusion after removing any one group.")
    months = sorted(df["month"].astype(str).unique())
    base = df[df["is_operational"]] if excl_nonop else df
    c1, c2, c3 = st.columns(3)
    measure = c1.selectbox("Measure", ["Call volume (calls per day)", "Median citizen response time"])
    dim_label = c2.selectbox("Break down by", ["District", "Origin", "Category", "Shift", "Priority"])
    dim = {"District": "District", "Origin": "Origin", "Category": "Category", "Shift": "shift", "Priority": "PriorityLabel"}[dim_label]
    c4, c5 = st.columns(2)
    a_m = c4.multiselect("Period A", months, default=months[0:3])
    b_m = c5.multiselect("Period B", months, default=months[6:9])
    mkey = "volume" if measure.startswith("Call") else "response"
    if a_m and b_m:
        res = A.contribution(base, dim, mkey, a_m, b_m, cap)

        def overall(d, months_):
            x = d[d["month"].astype(str).isin(months_)]
            if mkey == "volume":
                return len(x) / max(x["date"].nunique(), 1)
            r = A.response_frame(x, cap)
            return r["rt"].median() if len(r) else np.nan

        tot_a, tot_b = overall(base, a_m), overall(base, b_m)
        unit = "calls/day" if mkey == "volume" else "min"
        st.metric(f"Overall change A -> B ({unit})", f"{tot_b - tot_a:+.1f}", f"{(tot_b / tot_a - 1) * 100:+.1f}% vs period A ({tot_a:.1f})")
        res_tbl = res.reset_index().rename(columns={"A": "Period A", "B": "Period B", "change": "Change"})
        fig = px.bar(res_tbl, x=dim, y="Change", color_discrete_sequence=["#2b6cb0"],
                     title=f"Change in {unit} by {dim_label.lower()} (B minus A)")
        plot(fig)
        table(res_tbl.round(1), hide_index=True)
        if mkey == "volume" and res["change"].abs().sum() > 0:
            top_g = res["change"].idxmax() if tot_b >= tot_a else res["change"].idxmin()
            st.success(f"Largest single contributor: **{top_g}** - {res.loc[top_g, 'share_of_net_change_pct']:.0f}% of the net change.")
        st.markdown("##### Leave-one-out test")
        excl = st.selectbox("Remove this group and re-test", ["(none)"] + [str(i) for i in res.index])
        if excl != "(none)":
            b2 = base[base[dim].astype(str) != excl]
            a2, bb2 = overall(b2, a_m), overall(b2, b_m)
            st.write(f"Without **{excl}**: A = {a2:.1f}, B = {bb2:.1f}, change = **{bb2 - a2:+.1f} {unit}** "
                     f"({(bb2 / a2 - 1) * 100:+.1f}%), versus {tot_b - tot_a:+.1f} ({(tot_b / tot_a - 1) * 100:+.1f}%) with it. "
                     + ("The conclusion **survives**: the change is not driven by this group alone."
                        if np.sign(bb2 - a2) == np.sign(tot_b - tot_a) and abs(bb2 - a2) > 0.4 * abs(tot_b - tot_a)
                        else "The change **largely disappears**: this group is driving it."))

    st.markdown("---")
    st.markdown("##### Prepared challenges (answers computed live)")
    with st.expander("Challenge 1 - 'Slow response is a District 7 problem.'"):
        mix = A.mix_adjusted_response(base, "District", "D7", cap)
        table(mix.round(1), hide_index=True)
        qt7 = A.queue_vs_travel(base[base["District"].isin(A.DISTRICTS)], "District", cap).loc[["D7", "D8"], ["queue_median", "travel_median"]].round(1)
        table(qt7)
        st.write("**Verdict:** partly true and more specific than management thinks. D7 is slower within every priority level, "
                 "so it is not a call-mix effect, and the extra delay is queueing for a unit (~16 min vs ~4 min in D8), "
                 "not driving. D6 and D1 are also above the city median. The slow-hour effect (06:00 and 18:00) is city-wide.")
    with st.expander("Challenge 2 - 'Call growth is being driven by one district.'"):
        q1, q3 = ["2026-01", "2026-02", "2026-03"], ["2026-07", "2026-08", "2026-09"]
        cd = A.contribution(base, "District", "volume", q1, q3).round(1)
        co = A.contribution(base, "Origin", "volume", q1, q3).round(1)
        table(cd)
        table(co)
        st.write("**Verdict:** not supported. D3 is the largest contributor (~40% of net growth) but D8 (~23%) and D5 (~17%) also rise, "
                 "and removing D3 still leaves ~5% growth. The sharper finding: the growth is officer-initiated (+23%) while "
                 "citizen-initiated calls fall ~3%; traffic-incident enforcement alone adds ~36 calls/day.")
