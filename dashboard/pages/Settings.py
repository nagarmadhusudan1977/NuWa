"""NuWa Research Platform — Settings Page.

Manages global dashboard settings, paths, hardware configurations,
caching directories, and displays system diagnostics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ── Ensure project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Settings",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject CSS ──────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Google Fonts ────────────────────────────────────────────────────────
st.markdown(
    """<link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">""",
    unsafe_allow_html=True,
)

# ── Imports ─────────────────────────────────────────────────────────────
from dashboard.backend.paths import dashboard_meta_root, project_root
from dashboard.backend.system_info import get_system_info
from dashboard.backend.config_builder import get_available_hardware_profiles
from dashboard.components.header import render_header

# ── Settings file loading/saving ───────────────────────────────────────
settings_path = dashboard_meta_root() / "settings.json"

default_settings = {
    "dataset_root": str(project_root() / "data" / "fixtures" / "imagenet" / "imagenet-mini"),
    "cache_dir": ".cache/nuwa",
    "custom_tasks_dir": ".nuwa_dashboard/custom_tasks",
    "hardware_profile": "rtx3050_4gb",
    "log_level": "INFO",
    "log_to_file": True,
}

if settings_path.exists():
    try:
        with settings_path.open("r", encoding="utf-8") as f:
            settings = json.load(f)
        # Merge missing defaults
        for k, v in default_settings.items():
            if k not in settings:
                settings[k] = v
    except Exception:
        settings = dict(default_settings)
else:
    settings = dict(default_settings)

# ── Title ───────────────────────────────────────────────────────────────
render_header("Global Settings", subtitle="Configure paths, profiles, and backend behaviors", icon="⚙️")

# ── Form ──
with st.form("settings_form"):
    st.markdown("### Paths Configuration")
    
    dataset_root = st.text_input(
        "Dataset Root Directory (Absolute Path)",
        value=settings.get("dataset_root"),
        help="Directory containing the ImageNet train/val splits.",
    )
    
    cache_dir = st.text_input(
        "Cache Directory",
        value=settings.get("cache_dir"),
        help="Target folder for caching features and intermediate outputs.",
    )
    
    custom_tasks_dir = st.text_input(
        "Custom Task Directory",
        value=settings.get("custom_tasks_dir"),
        help="Sub-task files and configs generated via Dataset Explorer.",
    )
    
    st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
    st.markdown("### Hardware & Performance Profiles")
    
    profiles = get_available_hardware_profiles()
    default_profile = settings.get("hardware_profile")
    profile_idx = profiles.index(default_profile) if default_profile in profiles else 0
    
    hardware_profile = st.selectbox(
        "Default Execution Profile",
        profiles,
        index=profile_idx,
        help="Predefined memory & execution settings optimized for specific GPUs.",
    )
    
    st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
    st.markdown("### Logging")
    
    log_level = st.radio(
        "Minimum Logging Severity",
        ["DEBUG", "INFO", "WARNING", "ERROR"],
        index=["DEBUG", "INFO", "WARNING", "ERROR"].index(settings.get("log_level", "INFO")),
        horizontal=True,
    )
    
    log_to_file = st.checkbox(
        "Log to filesystem files",
        value=settings.get("log_to_file", True),
    )
    
    # Save button
    submitted = st.form_submit_button("Save Settings", type="primary")
    if submitted:
        settings["dataset_root"] = dataset_root
        settings["cache_dir"] = cache_dir
        settings["custom_tasks_dir"] = custom_tasks_dir
        settings["hardware_profile"] = hardware_profile
        settings["log_level"] = log_level
        settings["log_to_file"] = log_to_file
        
        try:
            with settings_path.open("w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
            st.success("Settings saved successfully!")
        except Exception as e:
            st.error(f"Failed to save settings: {e}")

# ── Cache Management ──
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### Cache Management")
col_c1, col_c2 = st.columns([2, 1])
with col_c1:
    st.write(
        "The pruning pipeline caches model activations and dimensions on disk to "
        "speed up OFP calibration. Clear this if you observe inconsistent feature maps or "
        "need to reclaim storage space."
    )
with col_c2:
    if st.button("Clear Streamlit & Pipeline Cache", type="secondary", use_container_width=True):
        st.cache_data.clear()
        st.success("Successfully cleared Streamlit local process caches.")

# ── Export & Import Settings ──
st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
st.markdown("### Export / Import Configuration")
exp_col, imp_col = st.columns(2)

with exp_col:
    st.markdown("**Export Settings**")
    st.write("Download your current settings as a JSON file to share or back up.")
    settings_json = json.dumps(settings, indent=2)
    st.download_button(
        label="Export Settings JSON",
        data=settings_json,
        file_name="nuwa_settings.json",
        mime="application/json",
        use_container_width=True
    )

with imp_col:
    st.markdown("**Import Settings**")
    st.write("Upload a previously exported settings JSON file to apply it.")
    uploaded_settings_file = st.file_uploader(
        "Choose settings JSON file",
        type=["json"],
        label_visibility="collapsed"
    )
    if uploaded_settings_file is not None:
        try:
            uploaded_data = json.load(uploaded_settings_file)
            valid = True
            for k in ["dataset_root", "cache_dir", "hardware_profile"]:
                if k not in uploaded_data:
                    valid = False
            if valid:
                with settings_path.open("w", encoding="utf-8") as f:
                    json.dump(uploaded_data, f, indent=2)
                st.success("Settings imported successfully! Please refresh or reload the page.")
                st.button("Reload Page", on_click=st.rerun)
            else:
                st.error("Invalid settings JSON structure. Missing key parameters.")
        except Exception as e:
            st.error(f"Failed to parse settings JSON: {e}")

# ── Diagnostic System Information readout ──
st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
st.markdown("### Diagnostics & System Info")

with st.expander("Show detailed hardware & PyTorch runtime diagnostics"):
    try:
        sinfo = get_system_info()
        st.json(sinfo)
    except Exception as e:
        st.error(f"Failed to query hardware stats: {e}")

# ── About ──
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### Project Info")
st.markdown(
    """
    * **Application name:** Class Specific ViT Pruning Dashboard & Research Platform
    * **Stack:** Streamlit, Plotly, PyTorch, Timm, Pandas, NumPy
    * **Deployment Mode:** 100% Offline / Local Sandboxed
    * **Development version:** 1.0.0
    """
)
