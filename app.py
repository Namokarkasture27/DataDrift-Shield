"""
DataDrift-Shield dashboard (live).

Terminal 1:  python src/self_heal.py --watch     (heals by itself when a CSV lands in data/incoming/)
Terminal 2:  streamlit run app.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import self_heal  # noqa: E402

REPORT_DIR = ROOT / "reports"
INCOMING = ROOT / "data" / "incoming"
LOG = ROOT / "outputs" / "pipeline_log.csv"

st.set_page_config(page_title="DataDrift-Shield", layout="wide")
st.title("DataDrift-Shield")
st.caption("A self-healing ML system: detect drift, explain it, retrain, test, and replace the model only if it is safe.")

ICON = {"done": "✅", "running": "⏳", "waiting": "⚪", "skipped": "➖"}
LABEL = {"detect": "Detect drift", "explain": "Explain (SHAP)", "retrain": "Retrain challenger",
         "test": "Test both models", "decide": "Decide", "report": "Write report"}


def banner(head):
    h = head.lower()
    if h.startswith("healthy") or h.startswith("idle") or "restored" in h:
        st.success(head)
    elif "replaced" in h:
        st.success("🛡️ " + head)
    elif "kept" in h or "waiting" in h or h.startswith("error"):
        st.warning(head)
    elif "drift" in h:
        st.error(head)
    else:
        st.info("⚙️ " + head)


def watcher_alive(stat):
    try:
        t = datetime.fromisoformat(stat["watcher_seen"])
        return (datetime.now(timezone.utc) - t).total_seconds() < 12
    except Exception:
        return False


def live_panel():
    stat = self_heal.read_status()
    banner(stat.get("headline", "Idle"))
    if watcher_alive(stat):
        st.caption("🟢 Watcher is running. Drop a CSV into data/incoming/ (or use the Add data tab).")
    else:
        st.caption("🔴 Watcher is not running. Start it with `python src/self_heal.py --watch`, "
                   "or use 'Process now' in the Add data tab.")
    c1, c2 = st.columns([1, 2])
    info = self_heal.get_model_info()
    with c1:
        st.subheader("Current model")
        st.metric("Version", f"v{info['version']}")
        st.write(f"Last changed: {info['updated_at']}")
        if info.get("auc_new") is not None:
            st.write(f"Score on newest data (AUC): **{info['auc_new']}**")
        st.write(f"Note: {info.get('note', '')}")
        if st.button("↩️ Restore previous model"):
            st.info(self_heal.restore_previous())
    with c2:
        st.subheader("Pipeline steps")
        steps = stat.get("steps", {})
        cols = st.columns(len(LABEL))
        for col, k in zip(cols, LABEL):
            col.markdown(f"{ICON.get(steps.get(k, 'waiting'), '⚪')}<br><small>{LABEL[k]}</small>",
                         unsafe_allow_html=True)
        res = stat.get("last_result")
        if res:
            st.write(f"**Last run:** {res['source']} · {res['rows']} rows · drifted: "
                     f"{res['drifted'] or 'none'} · action: {res['action']}")
            st.caption(res.get("reason", ""))


if hasattr(st, "fragment"):
    live_panel = st.fragment(run_every=3)(live_panel)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Live status", "Retraining", "Drift & SHAP", "GenAI report", "Add data"])

with tab1:
    live_panel()

with tab2:
    st.subheader("Champion vs challenger (score on new data)")
    if LOG.exists():
        log = pd.read_csv(LOG, on_bad_lines="skip")
        rt = log[log["action"] == "retrained"].copy()
        if len(rt):
            rt["run"] = range(1, len(rt) + 1)
            st.line_chart(rt.set_index("run")[["champion_auc_new", "challenger_auc_new"]])
            st.caption("Each point is one retraining run. The challenger replaces the champion only if it wins "
                       "and does not get worse on the original data.")
        else:
            st.info("No retraining has happened yet.")
        st.dataframe(log.iloc[::-1])
    else:
        st.info("No runs yet. Add a data file to start.")
    old = ROOT / "outputs" / "retraining_log.csv"
    if old.exists():
        st.subheader("Model version history (earlier retraining log)")
        st.dataframe(pd.read_csv(old, on_bad_lines="skip"))
        st.caption("A challenger is promoted only when it beats the champion's ROC-AUC on the same test set.")

with tab3:
    st.subheader("Drift check (simulate a shift)")
    cfg = self_heal.load_config()
    data_path = ROOT / cfg["dataset"]
    if data_path.exists():
        df = pd.read_csv(data_path)
        feats = [f for f in cfg["monitor_features"] if f in df.columns]
        for f in feats:
            df[f] = pd.to_numeric(df[f], errors="coerce")
        clean = df[feats].dropna()
        ref = clean.sample(frac=cfg["reference_fraction"], random_state=cfg.get("random_state", 42))
        inc = clean.drop(ref.index).copy()
        pct = st.slider("Shift in MonthlyCharges for the incoming batch (%)", 0, 50, 20, 5)
        if "MonthlyCharges" in inc:
            inc["MonthlyCharges"] *= 1 + pct / 100
        rows = []
        for f in feats:
            r = ks_2samp(ref[f], inc[f])
            rows.append({"feature": f, "ks_statistic": round(float(r.statistic), 4),
                         "p_value": round(float(r.pvalue), 6),
                         "status": "DRIFT" if r.pvalue < cfg["alpha"] else "No drift"})
        st.dataframe(pd.DataFrame(rows).style.apply(
            lambda r: ["background-color:#ffd6d6" if r["status"] == "DRIFT" else ""] * len(r), axis=1),
            use_container_width=True)
    st.subheader("SHAP explainability")
    a, b = st.columns(2)
    for col, name, cap in ((a, "shap_feature_importance.png", "Global feature importance"),
                           (b, "shap_summary.png", "SHAP summary")):
        p = REPORT_DIR / name
        if p.exists():
            col.image(str(p), caption=cap)
        else:
            col.info("Run src/explain_model.py to create this plot.")

with tab4:
    st.subheader("GenAI diagnostic report (Gemini)")
    g = REPORT_DIR / "gemini_diagnostic_report.md"
    if g.exists():
        st.markdown(g.read_text(encoding="utf-8"))
    else:
        st.info("Run src/generate_report.py to create the Gemini diagnostic report.")
    st.divider()
    st.subheader("Latest self-healing report")
    p = REPORT_DIR / "pipeline_report.md"
    st.markdown(p.read_text(encoding="utf-8")) if p.exists() else st.info("No self-healing run yet.")

with tab5:
    st.subheader("Add new data")
    st.caption("A file saved in data/incoming/ is picked up by the watcher automatically. "
               "It needs the same columns as the training data, plus the target column for retraining.")
    up = st.file_uploader("Upload a CSV", type="csv")
    if up is not None and st.button("Send to the watcher"):
        INCOMING.mkdir(parents=True, exist_ok=True)
        (INCOMING / up.name).write_bytes(up.getvalue())
        st.success(f"Saved {up.name} to data/incoming/.")
    if st.button("Generate demo drift file"):
        st.success(f"Created {self_heal.make_demo_file().name} in data/incoming/.")
    waiting = sorted(INCOMING.glob("*.csv")) if INCOMING.exists() else []
    if waiting:
        st.write("Waiting files: " + ", ".join(f.name for f in waiting))
        use_llm = st.checkbox("Write report with Gemini (needs key)", value=False)
        if st.button("Process now (if the watcher is not running)"):
            with st.spinner("Healing..."):
                for f in waiting:
                    self_heal.process_file(f, use_llm=use_llm)
            st.success("Done. See Live status.")
    else:
        st.write("No files waiting.")
