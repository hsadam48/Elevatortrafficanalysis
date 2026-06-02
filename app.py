import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from lift_sim import SimConfig, BuildingSpec, ElevatorSpec, ShiftSpec, run, export_config

st.set_page_config(
    page_title="Elevator Traffic Planner",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root{
  --navy:#102A43;
  --blue:#1F4E79;
  --gold:#F4A261;
  --green:#2D6A4F;
  --red:#B42318;
  --soft:#F5F7FA;
  --line:#D9E2EC;
}
.stApp { background: linear-gradient(180deg, #F7FAFC 0%, #FFFFFF 45%); }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
.hero {
  border-radius: 22px;
  padding: 28px 32px;
  background: linear-gradient(135deg, #102A43 0%, #1F4E79 63%, #365F91 100%);
  color: white;
  box-shadow: 0 14px 35px rgba(16,42,67,.18);
  margin-bottom: 18px;
}
.hero h1 { font-size: 34px; line-height: 1.1; margin: 0 0 8px 0; color:white; }
.hero p { font-size: 15px; opacity: .92; margin: 0; max-width: 950px; }
.badge {
  display: inline-block;
  padding: 6px 11px;
  border-radius: 999px;
  background: rgba(244,162,97,.18);
  color: #FFE8D1;
  border: 1px solid rgba(244,162,97,.42);
  font-weight: 700;
  font-size: 12px;
  margin-bottom: 12px;
}
.card {
  border: 1px solid var(--line);
  background: rgba(255,255,255,.96);
  border-radius: 18px;
  padding: 18px 20px;
  box-shadow: 0 7px 20px rgba(16,42,67,.06);
  margin-bottom: 14px;
}
.section-title {
  color: var(--navy);
  font-weight: 800;
  letter-spacing: .2px;
  font-size: 18px;
  margin: 6px 0 12px 0;
}
.small-muted { color:#627D98; font-size: 13px; }
.pass-box { border-left: 6px solid #2D6A4F; background:#ECFDF3; padding:14px 16px; border-radius:13px; }
.fail-box { border-left: 6px solid #B42318; background:#FEF3F2; padding:14px 16px; border-radius:13px; }
div[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid #D9E2EC;
  padding: 15px 16px;
  border-radius: 18px;
  box-shadow: 0 6px 18px rgba(16,42,67,.05);
}
.stButton>button {
  border-radius: 14px;
  padding: .75rem 1rem;
  font-weight: 800;
  box-shadow: 0 8px 18px rgba(31,78,121,.18);
}
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #D9E2EC; }
hr { border: none; border-top: 1px solid #D9E2EC; margin: 16px 0; }
</style>
""", unsafe_allow_html=True)

PRESETS = {
    "Construction Passenger Elevator — 20 Floors / 2 Elevators": {
        "total_floors": 20, "floor_height_m": 3.0, "occupied_population": 400,
        "number_of_elevators": 2, "capacity_persons": 16, "capacity_kg": 1200, "speed_mps": 0.9,
        "simulation_duration_min": 60, "target_awt_s": 60.0, "target_hc_pct": 12.0, "target_interval_s": 90.0,
    },
    "High-Rise Tower Elevators — 35 Floors / 3 Elevators": {
        "total_floors": 35, "floor_height_m": 3.4, "occupied_population": 850,
        "number_of_elevators": 3, "capacity_persons": 20, "capacity_kg": 1500, "speed_mps": 1.6,
        "simulation_duration_min": 90, "target_awt_s": 60.0, "target_hc_pct": 12.0, "target_interval_s": 90.0,
    },
    "Tower Fit-Out Elevator Peak — 28 Floors / 4 Elevators": {
        "total_floors": 28, "floor_height_m": 3.2, "occupied_population": 1200,
        "number_of_elevators": 4, "capacity_persons": 18, "capacity_kg": 1350, "speed_mps": 1.2,
        "simulation_duration_min": 120, "target_awt_s": 55.0, "target_hc_pct": 14.0, "target_interval_s": 80.0,
    },
}

def value_from_preset(preset, key):
    return PRESETS[preset][key]

st.markdown("""
<div class="hero">
  <div class="badge">PRE-DESIGNED ONLINE DASHBOARD</div>
  <h1>Construction Passenger Elevator Traffic Planner</h1>
  <p>Professional web interface for RTT, interval, handling capacity, average waiting time, peak traffic simulation, charts, and PDF report generation.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Dashboard Controls")
    preset = st.selectbox("Pre-designed scenario", list(PRESETS.keys()))

    st.markdown("---")
    st.markdown("#### Project Details")
    project_name = st.text_input("Project Name", "Radiant Construction Elevator Study")
    project_ref = st.text_input("Project Reference", "LIFT-TRAFFIC-001")
    prepared_by = st.text_input("Prepared By", "ATGC / Site Planning Team")

    st.markdown("#### Building")
    total_floors = st.number_input("Total Floors", 2, 100, value_from_preset(preset, "total_floors"), 1)
    floor_height_m = st.number_input("Floor Height (m)", 2.0, 6.0, value_from_preset(preset, "floor_height_m"), 0.1)
    occupied_population = st.number_input("Site Population / Workers", 1, 10000, value_from_preset(preset, "occupied_population"), 10)

    st.markdown("#### Elevator Group")
    number_of_elevators = st.number_input("Number of Elevators", 1, 10, value_from_preset(preset, "number_of_elevators"), 1)
    capacity_persons = st.number_input("Capacity / Elevator (persons)", 4, 40, value_from_preset(preset, "capacity_persons"), 1)
    capacity_kg = st.number_input("Capacity / Elevator (kg)", 300, 5000, value_from_preset(preset, "capacity_kg"), 50)
    speed_mps = st.number_input("Rated Speed (m/s)", 0.3, 6.0, value_from_preset(preset, "speed_mps"), 0.1)
    loading_factor = st.slider("Practical Loading Factor", 0.50, 1.00, 0.80, 0.05)

    with st.expander("Advanced door / movement settings"):
        door_open_time_s = st.number_input("Door Open Time (s)", 1.0, 10.0, 3.0, 0.5)
        door_close_time_s = st.number_input("Door Close Time (s)", 1.0, 10.0, 3.5, 0.5)
        acceleration_mps2 = st.number_input("Acceleration (m/s²)", 0.2, 2.5, 0.6, 0.1)

    st.markdown("#### Performance Targets")
    target_awt_s = st.number_input("Target Average Waiting Time (s)", 10.0, 300.0, value_from_preset(preset, "target_awt_s"), 5.0)
    target_hc_pct = st.number_input("Target Handling Capacity % / 5 min", 1.0, 50.0, value_from_preset(preset, "target_hc_pct"), 0.5)
    target_interval_s = st.number_input("Target Interval (s)", 10.0, 300.0, value_from_preset(preset, "target_interval_s"), 5.0)

    st.markdown("#### Simulation")
    simulation_duration_min = st.number_input("Simulation Duration (min)", 10, 240, value_from_preset(preset, "simulation_duration_min"), 10)
    algorithm = st.selectbox("Dispatch Algorithm", ["nearest", "scan", "look"], index=0)
    random_seed = st.number_input("Random Seed", 1, 99999, 42, 1)

    run_button = st.button("Run Traffic Analysis", type="primary", use_container_width=True)

left, right = st.columns([1.2, .8])
with left:
    st.markdown("<div class='card'><div class='section-title'>Planning Methodology</div><div class='small-muted'>The dashboard applies round trip time, 5-minute handling capacity, interval, AWT estimation, and discrete-event passenger arrival simulation for construction passenger elevator planning.</div></div>", unsafe_allow_html=True)
with right:
    st.markdown("<div class='card'><div class='section-title'>Report Output</div><div class='small-muted'>After running, you can download a professional PDF report, charts, and the editable JSON configuration.</div></div>", unsafe_allow_html=True)

if run_button:
    output_dir = Path("elevator_sim_output")
    output_dir.mkdir(exist_ok=True)
    for old in output_dir.glob("*"):
        if old.is_file():
            old.unlink()

    cfg = SimConfig(
        project_name=project_name,
        project_ref=project_ref,
        prepared_by=prepared_by,
        date=datetime.now().strftime("%d %B %Y"),
        building=BuildingSpec(
            total_floors=int(total_floors),
            floor_height_m=float(floor_height_m),
            occupied_population=int(occupied_population),
        ),
        elevators=[
            ElevatorSpec(
                name=f"Elevator {i+1}",
                rated_capacity_persons=int(capacity_persons),
                rated_capacity_kg=int(capacity_kg),
                rated_speed_mps=float(speed_mps),
                door_open_time_s=float(door_open_time_s),
                door_close_time_s=float(door_close_time_s),
                acceleration_mps2=float(acceleration_mps2),
                loading_factor=float(loading_factor),
            ) for i in range(int(number_of_elevators))
        ],
        shifts=[
            ShiftSpec("Day Shift", 7.0, 15.0, int(occupied_population * 0.55), 11.5, 20),
            ShiftSpec("Swing Shift", 15.0, 23.0, int(occupied_population * 0.35), 19.0, 20),
        ],
        algorithm=algorithm,
        simulation_duration_min=int(simulation_duration_min),
        random_seed=int(random_seed),
        target_awt_s=float(target_awt_s),
        target_hc_pct=float(target_hc_pct),
        target_interval_s=float(target_interval_s),
        output_dir=str(output_dir),
        report_filename="elevator_traffic_report.pdf",
    )

    with st.spinner("Running calculations, simulation, charts, and PDF report..."):
        pdf_path, ae_result, sim_result = run(cfg)
        config_path = output_dir / "elevator_sim_config.json"
        export_config(cfg, str(config_path))
        zip_path = output_dir / "elevator_sim_results.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in output_dir.glob("*"):
                if file.is_file() and file.name != zip_path.name:
                    zf.write(file, arcname=file.name)

    group = ae_result["group"]
    req = ae_result["requirements"]
    overall_ok = req["meets_awt_target"] and req["meets_hc_target"] and req["meets_interval_target"]

    st.markdown("<div class='section-title'>Executive Summary</div>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Average RTT", f"{group['avg_rtt_s']} s")
    m2.metric("Interval", f"{group['interval_s']} s")
    m3.metric("Estimated AWT", f"{group['awt_s']} s")
    m4.metric("HC / 5 min", f"{group['hc_percentage']} %")
    m5.metric("Completed Trips", f"{sim_result['total_completed']}")

    if overall_ok:
        st.markdown("<div class='pass-box'><b>Overall Result: COMPLIANT</b><br>The selected elevator arrangement meets the configured AWT, interval, and handling-capacity targets.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='fail-box'><b>Overall Result: REVIEW REQUIRED</b><br>One or more planning targets are not achieved. Review the recommendation section in the PDF report.</div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Charts", "Tables", "Downloads"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='section-title'>Compliance Checklist</div>", unsafe_allow_html=True)
            compliance_df = pd.DataFrame([
                ["Average Waiting Time", f"{group['awt_s']} s", f"≤ {target_awt_s} s", "PASS" if req["meets_awt_target"] else "FAIL"],
                ["Handling Capacity", f"{group['hc_percentage']} %", f"≥ {target_hc_pct} %", "PASS" if req["meets_hc_target"] else "FAIL"],
                ["Interval", f"{group['interval_s']} s", f"≤ {target_interval_s} s", "PASS" if req["meets_interval_target"] else "FAIL"],
            ], columns=["Item", "Calculated", "Target", "Status"])
            st.dataframe(compliance_df, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("<div class='section-title'>Elevator Count Recommendation</div>", unsafe_allow_html=True)
            rec_df = pd.DataFrame([
                ["To meet AWT target", req["recommended_elevators_for_awt"]],
                ["To meet HC target", req["recommended_elevators_for_hc"]],
                ["Currently configured", len(cfg.elevators)],
            ], columns=["Criterion", "Minimum Elevators"])
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

    with tab2:
        chart_files = [
            ("chart_rtt.png", "RTT and Handling Capacity"),
            ("chart_service.png", "Service Level Analysis"),
            ("chart_traffic.png", "Traffic Flow"),
            ("chart_schematic.png", "Elevator Arrangement Schematic"),
            ("chart_histogram.png", "Wait Time Distribution"),
        ]
        for chart, caption in chart_files:
            chart_path = output_dir / chart
            if chart_path.exists():
                st.image(str(chart_path), caption=caption, use_container_width=True)

    with tab3:
        st.markdown("<div class='section-title'>Individual Elevator Analytical Results</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(ae_result["individual"]), use_container_width=True, hide_index=True)
        st.markdown("<div class='section-title'>Simulation Elevator Statistics</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(sim_result["elevator_stats"]), use_container_width=True, hide_index=True)
        st.markdown("<div class='section-title'>Time Series</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(sim_result["time_series"]), use_container_width=True, hide_index=True)

    with tab4:
        d1, d2, d3 = st.columns(3)
        with d1:
            with open(pdf_path, "rb") as f:
                st.download_button("Download PDF Report", f, file_name="elevator_traffic_report.pdf", mime="application/pdf", use_container_width=True)
        with d2:
            with open(config_path, "rb") as f:
                st.download_button("Download JSON Config", f, file_name="elevator_sim_config.json", mime="application/json", use_container_width=True)
        with d3:
            with open(zip_path, "rb") as f:
                st.download_button("Download All Results ZIP", f, file_name="elevator_sim_results.zip", mime="application/zip", use_container_width=True)
else:
    st.markdown("<div class='card'><div class='section-title'>Ready to Run</div><div class='small-muted'>Select a pre-designed scenario from the sidebar, adjust project values if required, and click <b>Run Traffic Analysis</b>. The app will generate summary cards, compliance tables, charts, PDF report, and downloadable files.</div></div>", unsafe_allow_html=True)
