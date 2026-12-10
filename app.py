# Ethanol or gasoline? Interactive dashboard for our CS370 project
# Run locally with:  streamlit run app.py
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Ethanol or gasoline?", layout="wide")

# ---------- Load the data exported from our Colab notebook ----------
@st.cache_data
def load_data():
    test = pd.read_csv("app_data.csv", parse_dates=["date"])   # May-June test visits with predictions
    history = pd.read_csv("history.csv", parse_dates=["date"]) # all visits, January-June
    return test, history

test, history = load_data()

st.title("Ethanol or gasoline at the next fill-up?")
st.write("Explore when Brazil's 70% rule flips, station by station, and how our models "
         "compare with simply repeating last week's answer. Data: ANP fuel price survey, "
         "1st semester 2026. Test period: May–June 2026.")

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
regions = sorted(test["region"].unique())
chosen_regions = st.sidebar.multiselect("Region", regions, default=regions)

states = sorted(test.loc[test["region"].isin(chosen_regions), "state"].unique())
chosen_states = st.sidebar.multiselect("State", states, default=states)

models = {"Logistic regression": "pred_lr", "Decision tree": "pred_dt", "Random forest": "pred_rf"}
chosen_model = st.sidebar.selectbox("Model", list(models.keys()))
col = models[chosen_model]

t = test[test["region"].isin(chosen_regions) & test["state"].isin(chosen_states)].copy()
h = history[history["region"].isin(chosen_regions) & history["state"].isin(chosen_states)]

if len(t) == 0:
    st.warning("No visits match these filters. Choose at least one region and state.")
    st.stop()

# ---------- Key numbers ----------
turning = t["prev_better"] != t["ethanol_better"]

def accuracy(pred):
    return (t[pred] == t["ethanol_better"]).mean()

def turning_caught(pred):
    if turning.sum() == 0:
        return 0.0
    return (t.loc[turning, pred] == t.loc[turning, "ethanol_better"]).mean()

def savings(pred):
    # saved when the model said ethanol and was right, minus lost when it said ethanol and was wrong
    said_ethanol = t[pred] == 1
    return t.loc[said_ethanol, "saving_if_ethanol"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test visits", f"{len(t):,}")
c2.metric("Turning points", f"{turning.sum():,}")
c3.metric(f"Accuracy: {chosen_model}", f"{accuracy(col):.1%}",
          f"{(accuracy(col) - accuracy('pred_prev')) * 100:+.1f} pts vs. repeat-last rule", delta_color="off")
c4.metric("Turning points caught", f"{turning_caught(col):.1%}", "repeat-last rule: 0%", delta_color="off")

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["Market over time", "Model vs. rule", "Switch alerts", "Savings"])

with tab1:
    st.subheader("Share of visits where ethanol was the better buy, by week")
    weekly = h.groupby(pd.Grouper(key="date", freq="W"))["ethanol_better"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weekly.index, weekly.values, color="seagreen", marker="o")
    ax.axvline(pd.Timestamp("2026-05-01"), color="gray", linestyle="--", label="Start of test period (May)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of visits")
    ax.legend()
    st.pyplot(fig)
    st.caption("Training months: January–April. Test months: May–June. "
               "The share rises as the sugarcane harvest begins.")

    st.subheader("Ethanol ÷ gasoline price ratio (each visit)")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(h["ratio"], bins=60, color="seagreen")
    ax.axvline(0.70, color="red", linestyle="--", label="70% rule")
    ax.axvline(0.75, color="orange", linestyle="--", label="75% alternative")
    ax.set_xlabel("Ratio")
    ax.set_ylabel("Number of visits")
    ax.legend()
    st.pyplot(fig)
    st.caption("Many stations sit just above 0.70, so small price changes flip the answer.")

with tab2:
    st.subheader("All models on the selected visits")
    rows = []
    for name, p in [("Repeat last answer", "pred_prev")] + list(models.items()):
        rows.append({"Model": name,
                     "Accuracy": round(accuracy(p), 3),
                     "Turning points caught": f"{turning_caught(p):.1%}",
                     "Savings vs. always gasoline (R$)": round(savings(p))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Savings assume a fill-up equal to 50 liters of gasoline, with ethanol giving 70% of the mileage.")

with tab3:
    st.subheader(f"Where {chosen_model} expected a switch")
    t["alert"] = t[col] != t["prev_better"]
    t["alert_right"] = t["alert"] & turning & (t[col] == t["ethanol_better"])
    by_town = (t.groupby(["state", "municipality"])
                 .agg(alerts=("alert", "sum"), real_switches=("alert_right", "sum"), visits=("alert", "size"))
                 .reset_index())
    by_town = by_town[by_town["alerts"] > 0]
    by_town["% of alerts right"] = (by_town["real_switches"] / by_town["alerts"] * 100).round(1)
    st.write(f"{int(t['alert'].sum()):,} switch alerts, {int(t['alert_right'].sum()):,} of them real switches.")
    st.dataframe(by_town.sort_values("alerts", ascending=False), hide_index=True, use_container_width=True)

with tab4:
    st.subheader("Extra savings vs. the repeat-last rule, by state (R$)")
    t["model_saving"] = t["saving_if_ethanol"].where(t[col] == 1, 0)
    t["rule_saving"] = t["saving_if_ethanol"].where(t["pred_prev"] == 1, 0)
    by_state = (t.groupby("state")[["model_saving", "rule_saving"]].sum()
                  .assign(extra=lambda d: d["model_saving"] - d["rule_saving"])["extra"]
                  .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["seagreen" if v >= 0 else "indianred" for v in by_state.values]
    ax.bar(by_state.index, by_state.values, color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("R$")
    st.pyplot(fig)
    st.caption("Positive = the model saved drivers more than repeating last week's answer.")

