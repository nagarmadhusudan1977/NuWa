"""NuWa Research Platform — Dataset Explorer Page.

Features:
  - Sidebar: dataset root input, scan trigger, sort, search
  - Stats bar: total classes / train / val counts
  - Class grid: 4-column cards with name, synset ID, counts, optional thumbnail
  - Sub-task builder expander: choose classes, name, preview, create & download
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Project root on sys.path ────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dataset Explorer",
    page_icon="📁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

st.markdown(
    """<link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">""",
    unsafe_allow_html=True,
)

# ── Imports ──────────────────────────────────────────────────────────────
from dashboard.backend.dataset_scanner import scan_dataset, discover_datasets
from dashboard.backend.config_builder import create_subtask_file
from dashboard.components.header import render_header, render_section_header
from dashboard.components.metric_card import render_metric_card
from dashboard.backend.paths import load_settings

# ═══════════════════════════════════════════════════════════════════════
# AUTO-DISCOVER DEFAULT DATASET ROOT
# ═══════════════════════════════════════════════════════════════════════
_settings = load_settings()
_settings_root = _settings.get("dataset_root")

_auto_root = ""
if _settings_root and Path(_settings_root).exists():
    _auto_root = str(Path(_settings_root))
else:
    _default_candidates = [
        _PROJECT_ROOT / "data" / "fixtures" / "imagenet" / "imagenet-mini",
        _PROJECT_ROOT / "data" / "fixtures" / "imagenet",
        _PROJECT_ROOT / "data" / "imagenet",
        _PROJECT_ROOT / "data" / "imagenet-mini",
    ]
    for _cand in _default_candidates:
        if _cand.exists():
            _auto_root = str(_cand)
            break


# ═══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        """<div class="nuwa-sidebar-logo">
             <div class="logo-text">🧠</div>
             <div class="logo-sub">Dataset Explorer</div>
           </div>""",
        unsafe_allow_html=True,
    )

    st.subheader("📂 Dataset Root")
    dataset_root = st.text_input(
        "Dataset root directory",
        value=st.session_state.get("ds_root", _auto_root),
        placeholder="/path/to/imagenet",
        label_visibility="collapsed",
    )
    if dataset_root:
        st.session_state["ds_root"] = dataset_root

    scan_clicked = st.button("🔍 Scan Dataset", type="primary", use_container_width=True)

    st.markdown("---")

    st.subheader("⚙️ Display Options")
    sort_by = st.selectbox(
        "Sort by",
        options=["Total count ↓", "Train count ↓", "Val count ↓", "Name A→Z"],
        index=0,
    )
    search_query = st.text_input(
        "Search classes",
        placeholder="e.g. cat, n01234567 …",
        value="",
    )
    cards_per_row = st.slider("Cards per row", min_value=2, max_value=6, value=4, step=1)

# ═══════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════
render_header(
    "Dataset Explorer",
    subtitle="Browse ImageNet classes, image counts, and build custom sub-tasks",
    icon="📁",
)

# ═══════════════════════════════════════════════════════════════════════
# SCAN LOGIC
# ═══════════════════════════════════════════════════════════════════════
if "ds_scan_result" not in st.session_state:
    st.session_state["ds_scan_result"] = None

# Trigger scan on button click OR on first load if auto_root found
if scan_clicked and dataset_root:
    with st.spinner("Scanning dataset…"):
        result = scan_dataset(dataset_root)
    st.session_state["ds_scan_result"] = result
elif st.session_state["ds_scan_result"] is None and _auto_root:
    with st.spinner(f"Auto-scanning {_auto_root}…"):
        result = scan_dataset(_auto_root)
    st.session_state["ds_scan_result"] = result

scan_result = st.session_state.get("ds_scan_result")

# ═══════════════════════════════════════════════════════════════════════
# NO RESULT STATE
# ═══════════════════════════════════════════════════════════════════════
if scan_result is None:
    st.info(
        "Enter a dataset root path in the sidebar and click **Scan Dataset** to begin.\n\n"
        "Expected layout: `<root>/train/<classname>/` and `<root>/val/<classname>/`"
    )
    st.stop()

if "error" in scan_result:
    st.error(f"Scan failed: {scan_result['error']}")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# STATS BAR
# ═══════════════════════════════════════════════════════════════════════
num_classes  = scan_result.get("num_classes", 0)
total_train  = scan_result.get("total_train", 0)
total_val    = scan_result.get("total_val", 0)

sb_c1, sb_c2, sb_c3 = st.columns(3)
with sb_c1:
    render_metric_card("Total Classes",       str(num_classes),        icon="🏷️",  color="#58a6ff")
with sb_c2:
    render_metric_card("Total Train Images",  f"{total_train:,}",      icon="🖼️",  color="#3fb950")
with sb_c3:
    render_metric_card("Total Val Images",    f"{total_val:,}",        icon="✅",   color="#bc8cff")

st.caption(f"Root: `{scan_result.get('root', dataset_root)}`")
st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# CLASS LIST — FILTER + SORT
# ═══════════════════════════════════════════════════════════════════════
classes: list[dict] = scan_result.get("classes", [])

# Search filter
if search_query.strip():
    q = search_query.strip().lower()
    classes = [
        c for c in classes
        if q in c["human_name"].lower()
        or q in c["folder_name"].lower()
        or q in (c["wnid"] or "").lower()
    ]

# Sort
if sort_by == "Name A→Z":
    classes = sorted(classes, key=lambda c: c["human_name"].lower())
elif sort_by == "Train count ↓":
    classes = sorted(classes, key=lambda c: c["train_count"], reverse=True)
elif sort_by == "Val count ↓":
    classes = sorted(classes, key=lambda c: c["val_count"], reverse=True)
else:  # Total count ↓ (default)
    classes = sorted(classes, key=lambda c: c["total_count"], reverse=True)

render_section_header(
    f"Classes ({len(classes)} shown{' · filtered' if search_query.strip() else ''})"
)

# ═══════════════════════════════════════════════════════════════════════
# CLASS GRID
# ═══════════════════════════════════════════════════════════════════════
if not classes:
    st.info("No classes match your search. Try a different query.")
else:
    _GRID_PAGE_SIZE = 80   # How many cards to show per page
    total_shown = min(len(classes), _GRID_PAGE_SIZE)

    for row_start in range(0, total_shown, cards_per_row):
        row_classes = classes[row_start: row_start + cards_per_row]
        cols = st.columns(cards_per_row)
        for col, cls in zip(cols, row_classes):
            with col:
                human_name  = cls.get("human_name", cls["folder_name"])
                wnid        = cls.get("wnid", "")
                train_count = cls.get("train_count", 0)
                val_count   = cls.get("val_count", 0)
                sample_paths = cls.get("sample_paths", [])

                st.markdown(
                    f"""
                    <div class="class-card">
                      <div class="class-name" title="{human_name}">{human_name[:28]}</div>
                      <div class="class-wnid">{wnid if wnid else cls['folder_name']}</div>
                      <div class="class-counts">
                        Train: {train_count:,} &nbsp;·&nbsp; Val: {val_count:,}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Thumbnail (first sample image if available)
                if sample_paths:
                    thumb_path = Path(sample_paths[0])
                    if thumb_path.exists():
                        try:
                            st.image(str(thumb_path), use_column_width=True)
                        except Exception:
                            pass

    if len(classes) > _GRID_PAGE_SIZE:
        st.caption(
            f"Showing first {_GRID_PAGE_SIZE} of {len(classes)} classes. "
            "Use the search box to narrow results."
        )

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# SUB-TASK BUILDER
# ═══════════════════════════════════════════════════════════════════════
all_scan_classes = scan_result.get("classes", [])
# Build list of (label, official_id) sorted by id
class_options = []
for c in sorted(all_scan_classes, key=lambda x: (x.get("official_id") or 9999, x["human_name"])):
    oid = c.get("official_id")
    label = f"[{oid:04d}] {c['human_name']}" if oid is not None else c["human_name"]
    class_options.append((label, oid, c["folder_name"]))

with st.expander("🛠️ Sub-task Builder", expanded=False):
    st.markdown("Build a custom class subset for targeted pruning experiments.")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        selection_mode = st.radio(
            "Selection mode",
            options=["10 classes", "25 classes", "50 classes", "100 classes", "Custom count", "Manual selection"],
            index=1,
            horizontal=False,
        )

        if selection_mode == "Custom count":
            n_classes = st.number_input(
                "Number of classes",
                min_value=1,
                max_value=max(1, len(all_scan_classes)),
                value=min(25, max(1, len(all_scan_classes))),
                step=1,
            )
            # Take top-N by total count
            selected_ids = [
                c.get("official_id")
                for c in all_scan_classes[:n_classes]
                if c.get("official_id") is not None
            ]
        elif selection_mode == "Manual selection":
            option_labels = [opt[0] for opt in class_options]
            chosen_labels = st.multiselect(
                "Choose classes",
                options=option_labels,
                default=[],
                max_selections=1000,
            )
            label_to_id = {opt[0]: opt[1] for opt in class_options}
            selected_ids = [
                label_to_id[lbl]
                for lbl in chosen_labels
                if label_to_id.get(lbl) is not None
            ]
        else:
            count_map = {"10 classes": 10, "25 classes": 25, "50 classes": 50, "100 classes": 100}
            n_classes = count_map[selection_mode]
            selected_ids = [
                c.get("official_id")
                for c in all_scan_classes[:n_classes]
                if c.get("official_id") is not None
            ]

        st.markdown("---")
        subtask_name = st.text_input(
            "Sub-task name",
            value=f"custom-{len(selected_ids)}",
            placeholder="e.g. my-subset-25",
        )

    with col_right:
        st.markdown("**Preview** (first 20 class IDs)")
        preview_ids = selected_ids[:20]
        if preview_ids:
            preview_str = ", ".join(str(i) for i in preview_ids)
            if len(selected_ids) > 20:
                preview_str += f", … (+{len(selected_ids) - 20} more)"
            st.code(preview_str, language="text")
            st.caption(f"Total selected: **{len(selected_ids)}** classes")
        else:
            st.info("No classes selected yet.")

        st.markdown("")
        col_create, col_dl = st.columns(2)

        with col_create:
            if st.button(
                "✅ Create Sub-task File",
                disabled=not (selected_ids and subtask_name.strip()),
                use_container_width=True,
                type="primary",
            ):
                safe_name = "".join(
                    c if (c.isalnum() or c in "_-") else "_"
                    for c in subtask_name.strip()
                )
                try:
                    out_path = create_subtask_file(selected_ids, safe_name)
                    st.success(f"Created Task: `{out_path.relative_to(_PROJECT_ROOT)}`")
                    
                    # Generate and save matching YAML config
                    from dashboard.backend.config_builder import build_config_dict, save_config
                    cfg_dict = build_config_dict(
                        experiment_name=f"deit_base_imagenet_{safe_name}",
                        model_name="deit_base_patch16_224",
                        dataset_root=dataset_root,
                        sub_task=safe_name,
                    )
                    cfg_path = save_config(cfg_dict, f"deit_base_imagenet_{safe_name}")
                    st.success(f"Created YAML: `{cfg_path.relative_to(_PROJECT_ROOT)}`")
                    
                    # Store for download
                    st.session_state["subtask_content"] = ",".join(str(i) for i in sorted(selected_ids))
                    st.session_state["subtask_filename"] = f"{safe_name}.txt"
                except Exception as exc:
                    st.error(f"Failed to create sub-task and YAML file: {exc}")


        with col_dl:
            # Show download button if content exists
            dl_content = st.session_state.get("subtask_content", "")
            dl_fname   = st.session_state.get("subtask_filename", "custom.txt")
            if dl_content:
                st.download_button(
                    label="⬇️ Download .txt",
                    data=dl_content,
                    file_name=dl_fname,
                    mime="text/plain",
                    use_container_width=True,
                )
            else:
                # Build on-the-fly even before creating file
                if selected_ids:
                    dl_data = ",".join(str(i) for i in sorted(selected_ids))
                    safe_dl = "".join(
                        c if (c.isalnum() or c in "_-") else "_"
                        for c in subtask_name.strip()
                    ) or "custom"
                    st.download_button(
                        label="⬇️ Download .txt",
                        data=dl_data,
                        file_name=f"{safe_dl}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

    # Show existing sub-task files
    st.markdown("---")
    st.markdown("**Existing Sub-task Files**")
    _subtask_dir = _PROJECT_ROOT / "data" / "sub_task" / "imagenet"
    if _subtask_dir.exists():
        _txt_files = sorted(_subtask_dir.glob("*.txt"))
        if _txt_files:
            for _txt in _txt_files:
                _content = _txt.read_text(encoding="utf-8").strip()
                _ids = [x for x in _content.split(",") if x.strip()]
                st.markdown(
                    f"""<div style="display:flex;align-items:center;gap:0.75rem;
                                  padding:0.5rem 0.75rem;border-radius:6px;
                                  background:#1c2128;border:1px solid #30363d;margin-bottom:0.35rem;">
                           <code style="color:#58a6ff;font-size:0.82rem;">{_txt.name}</code>
                           <span style="color:#8b949e;font-size:0.8rem;">{len(_ids)} classes</span>
                        </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No sub-task files found yet.")
    else:
        st.caption("Sub-task directory not found.")
