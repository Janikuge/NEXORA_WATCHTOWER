"""NEXORA WATCHTOWER dashboard (Streamlit).

Run the pipeline in one terminal:   python main.py --no-window
Run the dashboard in another:       streamlit run dashboard.py
The dashboard only reads results/live_state.json, live_frame.jpg and the CSV log.
"""
import json
import time

import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="NEXORA WATCHTOWER", layout="wide")
st.title("NEXORA WATCHTOWER")
st.caption("Visual drone detection, tracking and behaviour verification - "
           "decision support only. An operator must verify every alert.")

refresh = st.sidebar.slider("Refresh interval (s)", 0.2, 3.0, 0.5)
auto = st.sidebar.checkbox("Auto-refresh", value=True)


def read_state():
    try:
        return json.loads(config.LIVE_STATE.read_text())
    except Exception:
        return None


state = read_state()

if state is None:
    st.warning("No pipeline data yet. Start it with: `python main.py --no-window`")
else:
    age = time.time() - state["updated"]
    status = "ONLINE" if age < 3 else "STALLED"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Detected objects", state["detected"])
    c2.metric("Tracked objects", state["tracked"])
    c3.metric("Priority alerts (events)", state["alert_counts"].get("PRIORITY ALERT", 0))
    c4.metric("FPS", state["fps"])
    c5.metric("System status", status)

    if not state.get("trained_model"):
        st.error("Baseline COCO model in use: it has NO drone class. "
                 "Train and load the drone model before trusting any result.")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Live monitoring")
        if config.LIVE_FRAME.exists():
            st.image(str(config.LIVE_FRAME), use_container_width=True)
    with right:
        st.subheader("Active tracks")
        if not state["objects"]:
            st.info("No tracked objects.")
        for o in state["objects"]:
            msg = f"#{o['id']} {o['class']} ({o['conf']:.2f}) - {o['alert']}\n\n{o['reason']}"
            if o["alert"] == "PRIORITY ALERT":
                st.error(msg)
            elif o["alert"] == "VERIFICATION":
                st.warning(msg)
            else:
                st.info(msg)

st.divider()
st.subheader("Event history")
if config.EVENT_LOG.exists():
    try:
        df = pd.read_csv(config.EVENT_LOG)
        st.dataframe(df.tail(100).iloc[::-1], use_container_width=True)
        if not df.empty:
            a, b = st.columns(2)
            a.bar_chart(df["alert"].value_counts())
            b.bar_chart(df["class"].value_counts())
            st.download_button("Download full log (CSV)",
                               df.to_csv(index=False), "detection_logs.csv")
    except Exception as e:
        st.write(f"Could not read log: {e}")
else:
    st.write("No events logged yet.")

if auto:
    time.sleep(refresh)
    st.rerun()
