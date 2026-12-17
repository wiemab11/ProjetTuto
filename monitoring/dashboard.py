import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

# Assumes this file is inside a subfolder of the project.
# Example: project/dashboard/app.py -> project root is parents[1].
PROJECT_DIR = Path(__file__).resolve().parents[1]

LOG_FILE = PROJECT_DIR / "monitoring" / "predictions_log.csv"
REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"
DATA_FILE = PROJECT_DIR / "cisa_kev_clean.csv"
DRIFT_REPORT = REPORT_DIR / "data_drift_report.html"
DRIFT_ALERT_FILE = REPORT_DIR / "drift_alerts.json"

st.set_page_config(
    page_title="CVE MLOps Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# 2. DATA DRIFT HELPERS
# ==========================================================

def drift_needs_update() -> bool:
    """Return True when the dataset is newer than the drift alert file."""
    if not DATA_FILE.exists():
        return False

    if not DRIFT_ALERT_FILE.exists():
        return True

    dataset_time = DATA_FILE.stat().st_mtime
    report_time = DRIFT_ALERT_FILE.stat().st_mtime
    return dataset_time > report_time


def run_drift_analysis() -> str:
    """Run the drift analysis module and return its console output."""
    result = subprocess.run(
        [sys.executable, "-m", "monitoring.drift"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    if result.returncode != 0:
        error_message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            error_message or "The drift analysis process failed."
        )

    return result.stdout


def load_drift_alert():
    """Load the JSON drift alert. Return None if it is missing or invalid."""
    if not DRIFT_ALERT_FILE.exists():
        return None

    try:
        with DRIFT_ALERT_FILE.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Unable to read Data Drift alert file: {error}")
        return None


# ==========================================================
# 3. CSS STYLE
# ==========================================================

st.markdown(
    """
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
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# 4. SIDEBAR
# ==========================================================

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
            "Prediction History",
        ],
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
        format_func=lambda seconds: f"Every {seconds} seconds",
    )

    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()


# ==========================================================
# 5. DASHBOARD
# ==========================================================

@st.fragment(run_every=refresh_interval)
def render_dashboard():
    st.title("🛡️ CVE MLOps Monitoring")
    st.caption(
        "Centralized monitoring of vulnerability prediction models"
    )

    # ------------------------------------------------------
    # Load prediction history
    # ------------------------------------------------------

    if not LOG_FILE.exists():
        st.error(f"Predictions log file not found: {LOG_FILE}")
        return

    try:
        df = pd.read_csv(LOG_FILE)
    except Exception as error:
        st.error(f"Unable to read prediction history: {error}")
        return

    if df.empty:
        st.warning("No predictions available.")
        return

    required_columns = {"duration_seconds", "timestamp", "status"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        st.error(
            "The prediction log is missing these required columns: "
            + ", ".join(sorted(missing_columns))
        )
        return

    # Convert columns to the correct types.
    df["duration_seconds"] = pd.to_numeric(
        df["duration_seconds"], errors="coerce"
    )
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )
    df["status"] = df["status"].astype(str).str.strip().str.lower()

    df = df.dropna(subset=["duration_seconds"])
    df = df.sort_values("timestamp", na_position="last")

    if df.empty:
        st.warning("No valid prediction records.")
        return

    # ------------------------------------------------------
    # Automatic Data Drift recalculation
    # ------------------------------------------------------

    if drift_needs_update():
        try:
            with st.spinner(
                "New dataset detected. Recalculating Data Drift..."
            ):
                output = run_drift_analysis()

            st.success("Data Drift analysis updated automatically.")

            if output.strip():
                with st.expander("Automatic Drift Analysis details"):
                    st.code(output)

        except Exception as error:
            st.error(f"Automatic Drift Analysis failed: {error}")

    # Load the alert after the possible recalculation.
    drift_alert = load_drift_alert()

    # ------------------------------------------------------
    # Calculate KPIs
    # ------------------------------------------------------

    total = len(df)
    successful = int((df["status"] == "success").sum())
    failed = int((df["status"] == "error").sum())

    success_rate = successful / total * 100 if total else 0.0
    failure_rate = failed / total * 100 if total else 0.0

    average_duration = df["duration_seconds"].mean()
    min_duration = df["duration_seconds"].min()
    max_duration = df["duration_seconds"].max()

    st.caption(
        f"Last dashboard refresh: {pd.Timestamp.now().strftime('%H:%M:%S')}"
    )

    # ======================================================
    # 6. OVERVIEW
    # ======================================================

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
            f"{average_duration * 1000:.2f} ms",
        )
        col2.metric(
            "Minimum Response Time",
            f"{min_duration * 1000:.2f} ms",
        )
        col3.metric(
            "Maximum Response Time",
            f"{max_duration * 1000:.2f} ms",
        )

        st.divider()
        st.markdown("### Monitoring Status")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("API Performance")
            if failure_rate == 0:
                st.success("No prediction errors recorded.")
            else:
                st.warning(
                    f"{failed} prediction errors recorded "
                    f"({failure_rate:.1f}%)."
                )

        with col2:
            st.subheader("Data Drift")
            if drift_alert is None:
                st.warning("No Data Drift alert file found.")
            elif drift_alert.get("dataset_drift", False):
                drift_share = drift_alert.get("drift_share", 0)
                st.error(
                    "⚠️ DATA DRIFT DETECTED — "
                    f"{float(drift_share):.2%}"
                )
            else:
                st.success("No significant Data Drift detected.")

        if drift_alert is not None:
            drifted_count = drift_alert.get("drifted_features_count", 0)
            total_features = drift_alert.get("total_features", 0)
            st.metric(
                "Drifted Features",
                f"{drifted_count} / {total_features}",
            )

        st.divider()
        st.markdown("### Recent Predictions")
        st.dataframe(
            df.sort_values("timestamp", ascending=False).head(5),
            use_container_width=True,
            hide_index=True,
        )

    # ======================================================
    # 7. PERFORMANCE MONITORING
    # ======================================================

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
                y_label="Response Time (ms)",
            )
        else:
            st.info("No valid timestamps available for the response-time chart.")

        st.divider()
        st.markdown("### Prediction Status Distribution")

        status_counts = df["status"].value_counts()
        st.bar_chart(
            status_counts,
            y_label="Number of Predictions",
        )

        st.divider()
        st.markdown("### Performance Statistics")

        stats = pd.DataFrame(
            {
                "Metric": [
                    "Total predictions",
                    "Successful predictions",
                    "Failed predictions",
                    "Success rate",
                    "Failure rate",
                    "Average duration (ms)",
                    "Minimum duration (ms)",
                    "Maximum duration (ms)",
                ],
                "Value": [
                    total,
                    successful,
                    failed,
                    f"{success_rate:.2f}%",
                    f"{failure_rate:.2f}%",
                    round(average_duration * 1000, 3),
                    round(min_duration * 1000, 3),
                    round(max_duration * 1000, 3),
                ],
            }
        )

        st.dataframe(
            stats,
            use_container_width=True,
            hide_index=True,
        )

    # ======================================================
    # 8. DATA DRIFT + ALERT MANAGEMENT
    # ======================================================

    elif page == "Data Drift":
        st.header("Data Drift Monitoring")

        if st.button("🔄 Recalculate Data Drift Now"):
            try:
                with st.spinner("Running Evidently AI analysis..."):
                    output = run_drift_analysis()

                st.success("Data Drift analysis completed!")

                if output.strip():
                    with st.expander("Execution details"):
                        st.code(output)

                st.rerun()

            except Exception as error:
                st.error(f"Drift recalculation failed: {error}")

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
                st.error("🚨 DATA DRIFT DETECTED")
            else:
                st.success("✅ NO SIGNIFICANT DATA DRIFT")

            col1, col2, col3 = st.columns(3)

            drifted_count = drift_alert.get("drifted_features_count", 0)
            total_features = drift_alert.get("total_features", 0)
            drift_share = float(drift_alert.get("drift_share", 0))
            drift_threshold = float(
                drift_alert.get("drift_threshold", 0)
            )

            col1.metric(
                "Drifted Features",
                f"{drifted_count} / {total_features}",
            )
            col2.metric("Drift Share", f"{drift_share:.2%}")
            col3.metric(
                "Detection Threshold",
                f"{drift_threshold:.0%}",
            )

            st.progress(min(max(drift_share, 0.0), 1.0))
            st.caption(
                f"Last analysis: "
                f"{drift_alert.get('timestamp', 'Unknown')}"
            )

            st.divider()
            st.markdown("### Drifted Features")

            features = drift_alert.get("drifted_features", [])

            if features:
                features_df = pd.DataFrame(features)
                st.dataframe(
                    features_df,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No individual feature drift detected.")

        st.divider()
        st.markdown("### Evidently AI Detailed Report")

        if DRIFT_REPORT.exists():
            try:
                html_report = DRIFT_REPORT.read_text(encoding="utf-8")
                components.html(
                    html_report,
                    height=1000,
                    scrolling=True,
                )
            except OSError as error:
                st.error(f"Unable to read the Evidently report: {error}")
        else:
            st.warning("Evidently HTML report not found.")

        st.info(
            "The dashboard refreshes its display periodically. "
            "To calculate a new drift result, execute monitoring/drift.py "
            "after updating the dataset."
        )

    # ======================================================
    # 9. PREDICTION HISTORY
    # ======================================================

    elif page == "Prediction History":
        st.header("Prediction History")
        st.caption("Explore and filter the prediction records")

        available_statuses = sorted(
            df["status"].dropna().unique().tolist()
        )

        selected_statuses = st.multiselect(
            "Filter by status",
            available_statuses,
            default=available_statuses,
        )

        filtered_df = df[df["status"].isin(selected_statuses)]

        st.metric("Filtered Predictions", len(filtered_df))

        st.dataframe(
            filtered_df.sort_values(
                "timestamp",
                ascending=False,
                na_position="last",
            ),
            use_container_width=True,
            hide_index=True,
        )

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction History",
            data=csv_data,
            file_name="predictions_history.csv",
            mime="text/csv",
        )


# ==========================================================
# 10. RUN DASHBOARD
# ==========================================================

render_dashboard()


# ==========================================================
# 11. FOOTER
# ==========================================================

st.divider()
st.caption(
    "CVE MLOps Platform | FastAPI • MLflow • Evidently AI • Streamlit"
)
