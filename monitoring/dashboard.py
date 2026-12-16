
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

LOG_FILE = PROJECT_DIR / "monitoring" / "predictions_log.csv"
REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"

DRIFT_REPORT = REPORT_DIR / "data_drift_report.html"
DRIFT_ALERT_FILE = REPORT_DIR / "drift_alerts.json"

st.set_page_config(
    page_title="CVE MLOps Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. STYLE CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e5e7eb;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: white;
}

h1, h2, h3 {
    color: #172554;
}

div[data-testid="stMetricValue"] {
    color: #1d4ed8;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡️ CVE MLOps")

    st.caption("Monitoring Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Performance Monitoring",
            "Data Drift",
            "Prediction History"
        ]
    )

    st.divider()

    st.markdown("### System Information")
    st.write("API: FastAPI")
    st.write("Tracking: MLflow")
    st.write("Drift: Evidently AI")
    st.write("Dashboard: Streamlit")

    st.divider()

    refresh_interval = st.selectbox(
        "Automatic refresh",
        options=[15, 30, 60, 120],
        index=1,
        format_func=lambda x: f"Every {x} seconds"
    )

    if st.button("🔄 Refresh Dashboard", width="stretch"):
        st.rerun()


# ==========================================
# 4. CHARGEMENT DES DONNEES
# ==========================================

@st.fragment(run_every=refresh_interval)
def render_dashboard():

    st.title("🛡️ CVE MLOps Monitoring")

    st.caption(
        "Centralized monitoring of vulnerability prediction models"
    )

    # Charger l'historique des prédictions
    if not LOG_FILE.exists():
        st.error("Predictions log file not found.")
        return

    try:
        df = pd.read_csv(LOG_FILE)
    except Exception as error:
        st.error(f"Unable to read prediction history: {error}")
        return

    if df.empty:
        st.warning("No predictions available.")
        return

    df["duration_seconds"] = pd.to_numeric(
        df["duration_seconds"], errors="coerce"
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )

    df = df.dropna(subset=["duration_seconds"])
    df = df.sort_values("timestamp")

    if df.empty:
        st.warning("No valid prediction records.")
        return

    # Charger les alertes Data Drift
    drift_alert = None

    if DRIFT_ALERT_FILE.exists():
        try:
            with open(
                DRIFT_ALERT_FILE,
                "r",
                encoding="utf-8"
            ) as file:
                drift_alert = json.load(file)

        except (json.JSONDecodeError, OSError) as error:
            st.warning(f"Unable to read drift alert: {error}")

    # Calcul des KPI
    total = len(df)

    successful = (df["status"] == "success").sum()
    failed = (df["status"] == "error").sum()

    success_rate = successful / total * 100
    failure_rate = failed / total * 100

    average_duration = df["duration_seconds"].mean()
    min_duration = df["duration_seconds"].min()
    max_duration = df["duration_seconds"].max()

    st.caption(
        f"Last dashboard refresh: {pd.Timestamp.now().strftime('%H:%M:%S')}"
    )

    # ==========================================
    # 5. OVERVIEW
    # ==========================================

    if page == "Overview":

        st.header("Dashboard Overview")

        st.markdown("### Performance Indicators")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Predictions", total)
        col2.metric("Successful", successful)
        col3.metric("Failed", failed)
        col4.metric("Success Rate", f"{success_rate:.1f}%")

        st.divider()

        st.markdown("### Execution Performance")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average Response Time",
            f"{average_duration * 1000:.2f} ms"
        )

        col2.metric(
            "Minimum Response Time",
            f"{min_duration * 1000:.2f} ms"
        )

        col3.metric(
            "Maximum Response Time",
            f"{max_duration * 1000:.2f} ms"
        )

        st.divider()

        st.markdown("### Monitoring Status")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("API Performance")

            if failure_rate == 0:
                st.success("No prediction errors recorded.")
            else:
                st.warning(f"{failed} prediction errors recorded.")

        with col2:
            st.subheader("Data Drift")

            if drift_alert is None:
                st.warning("No Data Drift alert file found.")

            elif drift_alert.get("dataset_drift", False):
                st.error(
                    f"⚠️ DATA DRIFT DETECTED — "
                    f"{drift_alert['drift_share']:.2%}"
                )

            else:
                st.success("No significant Data Drift detected.")

        if drift_alert is not None:
            st.metric(
                "Drifted Features",
                f"{drift_alert['drifted_features_count']} / "
                f"{drift_alert['total_features']}"
            )

        st.divider()

        st.markdown("### Recent Predictions")

        st.dataframe(
            df.tail(5).sort_values(
                "timestamp", ascending=False
            ),
            width="stretch",
            hide_index=True
        )

    # ==========================================
    # 6. PERFORMANCE MONITORING
    # ==========================================

    elif page == "Performance Monitoring":

        st.header("Performance Monitoring")

        st.markdown("### Response Time Analysis")

        chart_df = df.dropna(subset=["timestamp"]).copy()

        if not chart_df.empty:

            chart_df = chart_df.set_index("timestamp")

            chart_df["duration_ms"] = (
                chart_df["duration_seconds"] * 1000
            )

            st.line_chart(
                chart_df[["duration_ms"]],
                y_label="Response Time (ms)"
            )

        st.divider()

        st.markdown("### Prediction Status Distribution")

        status_counts = df["status"].value_counts()

        st.bar_chart(
            status_counts,
            y_label="Number of Predictions"
        )

        st.divider()

        st.markdown("### Performance Statistics")

        stats = pd.DataFrame({
            "Metric": [
                "Total predictions",
                "Successful predictions",
                "Failed predictions",
                "Success rate",
                "Failure rate",
                "Average duration (ms)",
                "Minimum duration (ms)",
                "Maximum duration (ms)"
            ],
            "Value": [
                total,
                successful,
                failed,
                f"{success_rate:.2f}%",
                f"{failure_rate:.2f}%",
                round(average_duration * 1000, 3),
                round(min_duration * 1000, 3),
                round(max_duration * 1000, 3)
            ]
        })

        st.dataframe(
            stats,
            width="stretch",
            hide_index=True
        )

    # ==========================================
    # 7. DATA DRIFT + ALERT MANAGEMENT
    # ==========================================

    elif page == "Data Drift":

        st.header("Data Drift Monitoring")

        st.caption(
            "Monitoring changes between reference and current datasets"
        )

        if drift_alert is None:

            st.warning(
                "No drift alert available. "
                "Run monitoring/drift.py first."
            )

        else:

            st.markdown("### Drift Alert Status")

            if drift_alert.get("dataset_drift", False):
                st.error(
                    "🚨 DATA DRIFT DETECTED"
                )
            else:
                st.success(
                    "✅ NO SIGNIFICANT DATA DRIFT"
                )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Drifted Features",
                f"{drift_alert['drifted_features_count']} / "
                f"{drift_alert['total_features']}"
            )

            col2.metric(
                "Drift Share",
                f"{drift_alert['drift_share']:.2%}"
            )

            col3.metric(
                "Detection Threshold",
                f"{drift_alert['drift_threshold']:.0%}"
            )

            st.progress(
                min(max(float(drift_alert["drift_share"]), 0.0), 1.0)
            )

            st.caption(
                f"Last analysis: {drift_alert.get('timestamp', 'Unknown')}"
            )

            st.divider()

            st.markdown("### Drifted Features")

            features = drift_alert.get("drifted_features", [])

            if features:

                features_df = pd.DataFrame(features)

                st.dataframe(
                    features_df,
                    width="stretch",
                    hide_index=True
                )

            else:
                st.success("No individual feature drift detected.")

        st.divider()

        st.markdown("### Evidently AI Detailed Report")

        if DRIFT_REPORT.exists():

            html_report = DRIFT_REPORT.read_text(
                encoding="utf-8"
            )

            components.html(
                html_report,
                height=1000,
                scrolling=True
            )

        else:
            st.warning("Evidently HTML report not found.")

        st.info(
            "The dashboard refreshes its display periodically. "
            "To calculate a new drift result, execute monitoring/drift.py "
            "after updating the dataset."
        )

    # ==========================================
    # 8. PREDICTION HISTORY
    # ==========================================

    elif page == "Prediction History":

        st.header("Prediction History")

        st.caption(
            "Explore and filter the prediction records"
        )

        available_statuses = sorted(
            df["status"].dropna().unique().tolist()
        )

        selected_status = st.multiselect(
            "Filter by status",
            available_statuses,
            default=available_statuses
        )

        filtered_df = df[
            df["status"].isin(selected_status)
        ]

        st.metric(
            "Filtered Predictions",
            len(filtered_df)
        )

        st.dataframe(
            filtered_df.sort_values(
                "timestamp", ascending=False
            ),
            width="stretch",
            hide_index=True
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction History",
            data=csv_data,
            file_name="predictions_history.csv",
            mime="text/csv"
        )


# ==========================================
# 9. LANCER LE DASHBOARD
# ==========================================

render_dashboard()

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "CVE MLOps Platform | FastAPI • MLflow • Evidently AI • Streamlit"
)
