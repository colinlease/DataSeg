# Requires: pip install plotly
try:
    import plotly.express as px
except ModuleNotFoundError:
    import streamlit as st
    st.error("Plotly is not installed. Please run `pip install plotly` in your environment.")
    px = None
# Standard imports and page config
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="DataSeg", layout="wide")

# Sidebar UI
with st.sidebar:
    st.title("DataSeg")
    with st.expander("More Tools"):
        st.markdown("- [DataWizard](https://datawizard.streamlit.app)")
        st.markdown("- [DataSampler](https://datasampler.streamlit.app)")
        st.markdown("- [DataBlender](https://datablender.streamlit.app)")

    st.text_input("Enter token from FileHub (coming soon)", disabled=True)

    # Fallback assignment if session state is missing but upload just occurred
    if 'uploaded_file' not in st.session_state and 'uploaded_file' in locals() and uploaded_file:
        st.session_state["uploaded_file"] = uploaded_file
    if 'df' not in st.session_state and 'uploaded_file' in locals() and uploaded_file:
        df_candidate = load_data(uploaded_file)
        if df_candidate is not None:
            st.session_state["df"] = df_candidate

    uploaded_file = st.session_state.get("uploaded_file")
    df = st.session_state.get("df")
    if uploaded_file is not None and df is not None:
        st.markdown("---")
        st.markdown("**File Summary**")
        st.markdown(f"- File Name: {uploaded_file.name}")
        st.markdown(f"- Rows: {df.shape[0]:,}")
        st.markdown(f"- Columns: {df.shape[1]:,}")

        # --- Export Segmented Data Button ---
        # Only show if segments have been defined
        if "segments" in st.session_state and st.session_state.segments:
            if st.button("Export Segmented Data"):
                # Build a dict of segment name -> DataFrame with segment rows
                defined_segments = {}
                for seg in st.session_state.segments:
                    base_df = df.copy()
                    group_masks = []
                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        mask = pd.Series(True, index=base_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=base_df.index, dtype=bool)
                        for idx in group:
                            rule = st.session_state.rules[idx]
                            col, op, val = rule["column"], rule["operator"], rule["value"]
                            if op in ["IN", "NOT IN"]:
                                val_list = val if isinstance(val, list) else [val]
                                cond = base_df[col].isin(val_list)
                                if op == "NOT IN":
                                    cond = ~cond
                            else:
                                if pd.api.types.is_numeric_dtype(base_df[col]):
                                    val_num = pd.to_numeric(val, errors="coerce")
                                    if op == "=":
                                        cond = base_df[col] == val_num
                                    elif op == "!=":
                                        cond = base_df[col] != val_num
                                    elif op == "<":
                                        cond = base_df[col] < val_num
                                    elif op == "<=":
                                        cond = base_df[col] <= val_num
                                    elif op == ">":
                                        cond = base_df[col] > val_num
                                    elif op == ">=":
                                        cond = base_df[col] >= val_num
                                    else:
                                        cond = pd.Series(False, index=base_df.index, dtype=bool)
                                else:
                                    cond = base_df[col].astype(str).eq(str(val)) if op == "=" else base_df[col].astype(str).ne(str(val))
                            cond = cond.fillna(False)
                            mask = mask & cond if logic == "AND" else mask | cond
                        group_masks.append(mask)
                    # Combine groups using saved operator (default AND for older segments)
                    if group_masks:
                        group_op = seg.get("group_operator", "AND")
                        combined_mask = group_masks[0]
                        for gm in group_masks[1:]:
                            combined_mask = combined_mask & gm if group_op == "AND" else combined_mask | gm
                        seg_df = base_df[combined_mask]
                    else:
                        seg_df = base_df.iloc[[]]
                    defined_segments[seg["name"]] = seg_df
                export_df = df.copy()
                for segment_name, segment_df in defined_segments.items():
                    export_df[segment_name] = df.index.isin(segment_df.index).astype(int)
                csv = export_df.to_csv(index=False)
                st.download_button("Download CSV", csv, file_name="segmented_data.csv", mime="text/csv")

# Main page title and subtitle
st.title("DataSeg – Define and Explore Segments")
st.caption("Upload a dataset and define logical rules to segment and filter your data interactively.")

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

# File loading and caching
@st.cache_data(show_spinner=False)
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    elif file.name.endswith(".xlsx"):
        return pd.read_excel(file)
    else:
        return None

if uploaded_file:
    df = load_data(uploaded_file)
    st.session_state["uploaded_file"] = uploaded_file
    st.session_state["df"] = df

    if "global_filters" not in st.session_state:
        st.session_state.global_filters = []

    def apply_global_filters(base_df):
        filtered_df = base_df.copy()
        for f in st.session_state.global_filters:
            col, op, val = f["column"], f["operator"], f["value"]
            if op in ["IN", "NOT IN"]:
                val_list = [v for v in val] if isinstance(val, list) else [val]
                if op == "IN":
                    filtered_df = filtered_df[filtered_df[col].isin(val_list)]
                else:
                    filtered_df = filtered_df[~filtered_df[col].isin(val_list)]
            else:
                try:
                    expression = f"`{col}` {op} {val}" if pd.api.types.is_numeric_dtype(filtered_df[col]) else f"`{col}` {op} '{val}'"
                    filtered_df = filtered_df.query(expression)
                except Exception as e:
                    st.warning(f"Failed to apply filter: {f}")
        return filtered_df
    df = apply_global_filters(df)

    st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]:,} columns.")
    st.dataframe(df.head(100), use_container_width=True)

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Rule Builder")

        # Initialize session state
        if "rules" not in st.session_state:
            st.session_state.rules = []

        # Define valid operators
        numeric_ops = ["=", "!=", "<", ">", "<=", ">="]
        categorical_ops = ["=", "!=", "IN", "NOT IN"]

        # Initialize widget session state keys before widget declarations
        # Determine default values for widgets
        default_col = df.columns[0]
        if "Column" not in st.session_state:
            st.session_state["Column"] = default_col
        selected_col = st.session_state["Column"]
        col_dtype = df[selected_col].dtype
        is_numeric = pd.api.types.is_numeric_dtype(col_dtype)
        ops = numeric_ops if is_numeric else categorical_ops
        if "Operator" not in st.session_state:
            st.session_state["Operator"] = "="
        selected_op = st.session_state["Operator"]
        if not is_numeric:
            try:
                unique_vals = sorted(df[selected_col].dropna().unique().tolist())
            except TypeError:
                unique_vals = df[selected_col].dropna().astype(str).unique().tolist()
                unique_vals.sort()
            if "Value" not in st.session_state:
                st.session_state["Value"] = unique_vals[0] if selected_op not in ["IN", "NOT IN"] else []
        else:
            if "Value (numeric)" not in st.session_state:
                st.session_state["Value (numeric)"] = ""
        if "Apply as global filter" not in st.session_state:
            st.session_state["Apply as global filter"] = False

        # Column selector
        col1, col2, col3 = st.columns([3, 2, 3])
        with col1:
            selected_col = st.selectbox("Column", df.columns, key="Column")
        # Determine column type again after widget
        col_dtype = df[selected_col].dtype
        is_numeric = pd.api.types.is_numeric_dtype(col_dtype)
        ops = numeric_ops if is_numeric else categorical_ops
        with col2:
            selected_op = st.selectbox("Operator", ops, key="Operator")
        with col3:
            if not is_numeric:
                try:
                    unique_vals = sorted(df[selected_col].dropna().unique().tolist())
                except TypeError:
                    unique_vals = df[selected_col].dropna().astype(str).unique().tolist()
                    unique_vals.sort()
                if selected_op in ["IN", "NOT IN"]:
                    rule_value = st.multiselect("Value", unique_vals, key="Value")
                else:
                    rule_value = st.selectbox("Value", unique_vals, key="Value")
            else:
                rule_value = st.text_input("Value (numeric)", key="Value (numeric)")
        is_global = st.checkbox("Apply as global filter", key="Apply as global filter")

        if st.button("Create Rule"):
            rule = {
                "column": selected_col,
                "operator": selected_op,
                "value": rule_value if isinstance(rule_value, list) else str(rule_value)
            }
            if is_global:
                st.session_state.global_filters.append(rule)
                df = apply_global_filters(load_data(uploaded_file))
                # Reset widgets by deleting session state keys and rerun
                for k in ["Column", "Operator", "Apply as global filter"]:
                    if k in st.session_state:
                        del st.session_state[k]
                if not is_numeric:
                    if "Value" in st.session_state:
                        del st.session_state["Value"]
                else:
                    if "Value (numeric)" in st.session_state:
                        del st.session_state["Value (numeric)"]
                st.rerun()
            elif len(st.session_state.rules) < 50:
                st.session_state.rules.append(rule)
                # Reset widgets by deleting session state keys and then force a rerun to sync widget state
                for k in ["Column", "Operator", "Apply as global filter"]:
                    if k in st.session_state:
                        del st.session_state[k]
                if not is_numeric:
                    if "Value" in st.session_state:
                        del st.session_state["Value"]
                else:
                    if "Value (numeric)" in st.session_state:
                        del st.session_state["Value (numeric)"]
                st.rerun()
            else:
                st.warning("Maximum of 15 rules allowed.")

        if st.session_state.rules:
            st.markdown("### Current Rules")
            for i, rule in enumerate(st.session_state.rules):
                col_text = f"{rule['column']} {rule['operator']} {rule['value']}"
                with st.container():
                    cols = st.columns([0.9, 0.1])
                    cols[0].markdown(f"**Rule {i+1}:** {col_text}")
                    if cols[1].button("🗑️", key=f"delete_{i}"):
                        st.session_state.rules.pop(i)
                        st.rerun()

        if st.session_state.global_filters:
            st.markdown("### Global Filters (Apply to All Segments)")
            for i, gf in enumerate(st.session_state.global_filters):
                gf_text = f"{gf['column']} {gf['operator']} {gf['value']}"
                with st.container():
                    cols = st.columns([0.9, 0.1])
                    cols[0].markdown(f"**Global Filter {i+1}:** {gf_text}")
                    if cols[1].button("🗑️", key=f"delete_gf_{i}"):
                        st.session_state.global_filters.pop(i)
                        df = apply_global_filters(load_data(uploaded_file))
                        st.rerun()

        st.subheader("Segment Builder")

        if "segments" not in st.session_state:
            st.session_state.segments = []

        if "temp_segment_rules" not in st.session_state:
            st.session_state.temp_segment_rules = []
        if "temp_segment_logic" not in st.session_state:
            st.session_state.temp_segment_logic = []

        segment_name = st.text_input("Segment Name")

        available_rule_indexes = list(range(len(st.session_state.rules)))
        if available_rule_indexes:
            st.markdown("#### Define a Rule Group (Logical Block)")
            with st.form("add_rule_group"):
                colA, colB = st.columns([3, 2])
                with colA:
                    rule_idx = st.multiselect(
                        "Select Rules to Include",
                        available_rule_indexes,
                        format_func=lambda i: f"Rule {i+1}: {st.session_state.rules[i]['column']} {st.session_state.rules[i]['operator']} {st.session_state.rules[i]['value']}",
                        key="add_rule_group-rule_idx"
                    )
                with colB:
                    rule_logic = st.radio("Relate rules using", ["AND", "OR"], index=0, key="add_rule_group-logic")
                submitted = st.form_submit_button("Add Group to Segment")
                if submitted and rule_idx:
                    st.session_state.temp_segment_rules.append(rule_idx)
                    st.session_state.temp_segment_logic.append(rule_logic)
                    st.rerun()

        if st.session_state.temp_segment_rules:
            st.markdown("#### Current Groups")
            for i, group in enumerate(st.session_state.temp_segment_rules):
                logic = st.session_state.temp_segment_logic[i]
                rule_descriptions = [
                    f"Rule {idx+1}: {st.session_state.rules[idx]['column']} {st.session_state.rules[idx]['operator']} {st.session_state.rules[idx]['value']}"
                    for idx in group
                ]
                with st.container():
                    cols = st.columns([0.9, 0.1])
                    cols[0].markdown(f"**Group {i+1}:** {f' {logic} '.join(rule_descriptions)}")
                    if cols[1].button("🗑️", key=f"delete_group_{i}"):
                        st.session_state.temp_segment_rules.pop(i)
                        st.session_state.temp_segment_logic.pop(i)
                        st.rerun()
                if i < len(st.session_state.temp_segment_rules) - 1:
                    st.markdown(f"**{st.session_state.get('group_operator', 'AND')}**")

        # --- Add group operator control above Save Segment ---
        group_operator = st.radio("Relate groups using", ["AND", "OR"], index=0, key="group_operator")

        # --- Save Segment block moved before segment display ---
        if st.button("Save Segment") and segment_name and st.session_state.temp_segment_rules:
            # Check for duplicate name
            if any(seg["name"] == segment_name for seg in st.session_state.segments):
                st.error(f"A segment named '{segment_name}' already exists. Please choose a different name.")
            # Check for duplicate definition
            elif any(
                seg["groups"] == st.session_state.temp_segment_rules and
                seg["logic"] == st.session_state.temp_segment_logic
                for seg in st.session_state.segments
            ):
                st.error("A segment with the same definition already exists.")
            else:
                st.session_state.segments.append({
                    "name": segment_name,
                    "groups": st.session_state.temp_segment_rules.copy(),
                    "logic": st.session_state.temp_segment_logic.copy(),
                    "group_operator": st.session_state.get("group_operator", "AND")
                })
                st.session_state.temp_segment_rules = []
                st.session_state.temp_segment_logic = []
                st.success(f"Segment '{segment_name}' saved.")
                st.rerun()

        # --- Segment display section ---
        if st.session_state.segments:
            st.markdown("### Defined Segments")
            for i, seg in enumerate(st.session_state.segments):
                with st.expander(label=seg["name"]):
                    filtered_df = df.copy()
                    group_masks = []
                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        mask = pd.Series(True, index=filtered_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=filtered_df.index, dtype=bool)
                        for idx in group:
                            rule = st.session_state.rules[idx]
                            col, op, val = rule["column"], rule["operator"], rule["value"]
                            if op in ["IN", "NOT IN"]:
                                val_list = val if isinstance(val, list) else [val]
                                cond = filtered_df[col].isin(val_list)
                                if op == "NOT IN":
                                    cond = ~cond
                            else:
                                if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                    val_num = pd.to_numeric(val, errors="coerce")
                                    if op == "=":
                                        cond = filtered_df[col] == val_num
                                    elif op == "!=":
                                        cond = filtered_df[col] != val_num
                                    elif op == "<":
                                        cond = filtered_df[col] < val_num
                                    elif op == "<=":
                                        cond = filtered_df[col] <= val_num
                                    elif op == ">":
                                        cond = filtered_df[col] > val_num
                                    elif op == ">=":
                                        cond = filtered_df[col] >= val_num
                                    else:
                                        cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                else:
                                    cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                            cond = cond.fillna(False)
                            mask = mask & cond if logic == "AND" else mask | cond
                        group_masks.append(mask)
                    # Combine group masks using group_operator
                    if group_masks:
                        group_op = seg.get("group_operator", "AND")
                        combined_mask = group_masks[0]
                        for gm in group_masks[1:]:
                            combined_mask = combined_mask & gm if group_op == "AND" else combined_mask | gm
                        filtered_df = filtered_df[combined_mask]
                    else:
                        filtered_df = filtered_df.iloc[[]]

                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        rule_descriptions = [
                            f"Rule {idx+1}: {st.session_state.rules[idx]['column']} {st.session_state.rules[idx]['operator']} {st.session_state.rules[idx]['value']}"
                            for idx in group
                        ]
                        st.markdown(f"• Group {j+1}: {f' {logic} '.join(rule_descriptions)}")
                        if j < len(seg["groups"]) - 1:
                            st.markdown(f"**{seg.get('group_operator', 'AND')}**")

                    with st.expander("Preview Filtered Segment Data (First 150 Rows)"):
                        if not filtered_df.empty:
                            st.dataframe(filtered_df.head(150), use_container_width=True)
                        else:
                            st.info("No data matches this segment.")

                    if st.button("🗑️ Delete", key=f"delete_segment_{i}"):
                        st.session_state.segments.pop(i)
                        st.rerun()

            # --- Segment Overlap Matrix ---
            if len(st.session_state.segments) >= 2:
                st.subheader("Segment Overlap Matrix")
                segment_names = [seg["name"] for seg in st.session_state.segments]

                # Ensure unique labels so Styler works with unique index/columns
                seen = {}
                unique_names = []
                for s in segment_names:
                    if s in seen:
                        seen[s] += 1
                        unique_names.append(f"{s} ({seen[s]})")
                    else:
                        seen[s] = 1
                        unique_names.append(s)

                overlap_matrix = pd.DataFrame(0, index=pd.Index(unique_names, name="Segment"), columns=unique_names)

                segment_indices = {}

                for i, seg in enumerate(st.session_state.segments):
                    filtered_df = df.copy()
                    group_masks = []
                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        mask = pd.Series(True, index=filtered_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=filtered_df.index, dtype=bool)
                        for idx in group:
                            rule = st.session_state.rules[idx]
                            col, op, val = rule["column"], rule["operator"], rule["value"]
                            if op in ["IN", "NOT IN"]:
                                val_list = val if isinstance(val, list) else [val]
                                cond = filtered_df[col].isin(val_list)
                                if op == "NOT IN":
                                    cond = ~cond
                            else:
                                if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                    val_num = pd.to_numeric(val, errors="coerce")
                                    if op == "=":
                                        cond = filtered_df[col] == val_num
                                    elif op == "!=":
                                        cond = filtered_df[col] != val_num
                                    elif op == "<":
                                        cond = filtered_df[col] < val_num
                                    elif op == "<=":
                                        cond = filtered_df[col] <= val_num
                                    elif op == ">":
                                        cond = filtered_df[col] > val_num
                                    elif op == ">=":
                                        cond = filtered_df[col] >= val_num
                                    else:
                                        cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                else:
                                    cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                            cond = cond.fillna(False)
                            mask = mask & cond if logic == "AND" else mask | cond
                        group_masks.append(mask)
                    if group_masks:
                        group_op = seg.get("group_operator", "AND")
                        combined_mask = group_masks[0]
                        for gm in group_masks[1:]:
                            combined_mask = combined_mask & gm if group_op == "AND" else combined_mask | gm
                        filtered_df = filtered_df[combined_mask]
                    else:
                        filtered_df = filtered_df.iloc[[]]
                    segment_indices[unique_names[i]] = set(filtered_df.index)

                for name1 in unique_names:
                    for name2 in unique_names:
                        overlap_count = len(segment_indices[name1].intersection(segment_indices[name2]))
                        overlap_matrix.loc[name1, name2] = overlap_count

                def color_matrix(df):
                    styled = pd.DataFrame("", index=df.index, columns=df.columns)
                    for i in df.index:
                        for j in df.columns:
                            if i == j:
                                styled.loc[i, j] = "background-color: #e0e0e0"  # grey
                            elif df.loc[i, j] == 0:
                                styled.loc[i, j] = "background-color: #d4edda"  # green
                            elif df.loc[i, j] < 10:
                                styled.loc[i, j] = "background-color: #fff3cd"  # yellow
                            else:
                                styled.loc[i, j] = "background-color: #f8d7da"  # red
                    return styled

                st.dataframe(overlap_matrix.style.apply(color_matrix, axis=None), use_container_width=True)

    with right_col:
        # --- Segment Summary Section ---
        st.subheader("Segment Summary")

        # --- Check overlap matrix and show warning if needed ---
        if "overlap_matrix" in locals() or "overlap_matrix" in globals():
            if len(st.session_state.segments) >= 2:
                has_overlap = any(
                    overlap_matrix.loc[i, j] > 0 and i != j
                    for i in overlap_matrix.index for j in overlap_matrix.columns
                )
                if has_overlap:
                    st.warning("Data overlap between segments.")

        if st.session_state.segments and not df.empty:
            col1, col2 = st.columns([2, 1])
            with col1:
                metric_col = st.selectbox("Summarize Metric", df.columns, index=0)
            with col2:
                agg_func = st.selectbox("Aggregation", ["AVG", "SUM", "COUNT", "COUNTD"], index=3)

            # Insert stratify and top 10 controls
            col3, col4 = st.columns([2, 2])
            with col3:
                stratify_by = st.selectbox("Stratify by (optional)", [""] + df.columns.tolist(), index=0)
            with col4:
                top_10_only = st.checkbox("Top 10", value=True)
                include_other = st.checkbox("Include 'Other'", value=False, help="Include an 'Other' category for unassigned/remaining data in both bar and pie charts.")

            summary_data = []

            metric_label = f"{agg_func}({metric_col})"

            for seg in st.session_state.segments:
                filtered_df = df.copy()
                group_masks = []
                for j, group in enumerate(seg["groups"]):
                    logic = seg["logic"][j]
                    mask = pd.Series(True, index=filtered_df.index, dtype=bool)
                    for idx in group:
                        rule = st.session_state.rules[idx]
                        col, op, val = rule["column"], rule["operator"], rule["value"]
                        if op in ["IN", "NOT IN"]:
                            val_list = val if isinstance(val, list) else [val]
                            cond = filtered_df[col].isin(val_list)
                            if op == "NOT IN":
                                cond = ~cond
                        else:
                            if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                val_num = pd.to_numeric(val, errors="coerce")
                                if op == "=":
                                    cond = filtered_df[col] == val_num
                                elif op == "!=":
                                    cond = filtered_df[col] != val_num
                                elif op == "<":
                                    cond = filtered_df[col] < val_num
                                elif op == "<=":
                                    cond = filtered_df[col] <= val_num
                                elif op == ">":
                                    cond = filtered_df[col] > val_num
                                elif op == ">=":
                                    cond = filtered_df[col] >= val_num
                                else:
                                    cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                            else:
                                cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                        cond = cond.fillna(False)
                        mask = mask & cond if logic == "AND" else mask | cond
                    group_masks.append(mask)
                # Combine group masks using group_operator
                if group_masks:
                    group_op = seg.get("group_operator", "AND")
                    combined_mask = group_masks[0]
                    for gm in group_masks[1:]:
                        combined_mask = combined_mask & gm if group_op == "AND" else combined_mask | gm
                    filtered_df = filtered_df[combined_mask]
                else:
                    filtered_df = filtered_df.iloc[[]]

                if stratify_by and stratify_by in filtered_df.columns:
                    cats = filtered_df[stratify_by].astype(str)
                    if top_10_only:
                        top10 = cats.value_counts().nlargest(10).index.tolist()
                        filtered_df[stratify_by] = cats.where(cats.isin(top10), "Other")
                    for cat in filtered_df[stratify_by].unique():
                        sub_df = filtered_df[filtered_df[stratify_by] == cat]
                        value = np.nan
                        if not sub_df.empty:
                            if agg_func == "AVG" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                value = sub_df[metric_col].mean()
                            elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                value = sub_df[metric_col].sum()
                            elif agg_func == "COUNT":
                                value = sub_df[metric_col].count()
                            elif agg_func == "COUNTD":
                                value = sub_df[metric_col].nunique()
                        summary_data.append({"Segment": seg["name"], "Category": cat, metric_label: value})
                else:
                    value = np.nan
                    if not filtered_df.empty:
                        if agg_func == "AVG" and pd.api.types.is_numeric_dtype(filtered_df[metric_col]):
                            value = filtered_df[metric_col].mean()
                        elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(filtered_df[metric_col]):
                            value = filtered_df[metric_col].sum()
                        elif agg_func == "COUNT":
                            value = filtered_df[metric_col].count()
                        elif agg_func == "COUNTD":
                            value = filtered_df[metric_col].nunique()
                    summary_data.append({"Segment": seg["name"], "Category": "All", metric_label: value})

            summary_df = pd.DataFrame(summary_data)

            if stratify_by and "Category" in summary_df:
                pivot_df = summary_df.pivot(index="Segment", columns="Category", values=metric_label).fillna(0)
                if include_other:
                    # Calculate 'Other' per stratification value and append to pivot_df
                    matched_indices = set()
                    for seg in st.session_state.segments:
                        filtered_df = df.copy()
                        for j, group in enumerate(seg["groups"]):
                            logic = seg["logic"][j]
                            mask = pd.Series(True, index=filtered_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=filtered_df.index, dtype=bool)
                            for idx in group:
                                rule = st.session_state.rules[idx]
                                col, op, val = rule["column"], rule["operator"], rule["value"]
                                if op in ["IN", "NOT IN"]:
                                    val_list = val if isinstance(val, list) else [val]
                                    cond = filtered_df[col].isin(val_list)
                                    if op == "NOT IN":
                                        cond = ~cond
                                else:
                                    if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                        val_num = pd.to_numeric(val, errors="coerce")
                                        if op == "=":
                                            cond = filtered_df[col] == val_num
                                        elif op == "!=":
                                            cond = filtered_df[col] != val_num
                                        elif op == "<":
                                            cond = filtered_df[col] < val_num
                                        elif op == "<=":
                                            cond = filtered_df[col] <= val_num
                                        elif op == ">":
                                            cond = filtered_df[col] > val_num
                                        elif op == ">=":
                                            cond = filtered_df[col] >= val_num
                                        else:
                                            cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                    else:
                                        cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                                cond = cond.fillna(False)
                                mask = mask & cond if logic == "AND" else mask | cond
                            filtered_df = filtered_df[mask]
                            matched_indices.update(filtered_df.index)
                    unmatched_df = df.loc[~df.index.isin(matched_indices)]
                    if not unmatched_df.empty:
                        unmatched_df[stratify_by] = unmatched_df[stratify_by].astype(str)
                        if top_10_only:
                            top10 = unmatched_df[stratify_by].value_counts().nlargest(10).index.tolist()
                            unmatched_df[stratify_by] = unmatched_df[stratify_by].where(unmatched_df[stratify_by].isin(top10), "Other")
                        for cat in unmatched_df[stratify_by].unique():
                            sub_df = unmatched_df[unmatched_df[stratify_by] == cat]
                            value = np.nan
                            if not sub_df.empty:
                                if agg_func == "AVG" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                    value = sub_df[metric_col].mean()
                                elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                    value = sub_df[metric_col].sum()
                                elif agg_func == "COUNT":
                                    value = sub_df[metric_col].count()
                                elif agg_func == "COUNTD":
                                    value = sub_df[metric_col].nunique()
                            pivot_df.loc["Other", cat] = value
                # Ensure 'Other' row exists (even if unmatched is empty) and fill NaNs
                if include_other and "Other" not in pivot_df.index:
                    pivot_df.loc["Other"] = 0
                pivot_df = pivot_df.fillna(0)
                proportions = pivot_df.div(pivot_df.sum(axis=1), axis=0)
                sorted_cols = proportions.sum().sort_values(ascending=False).index
                pivot_df = pivot_df[sorted_cols]
                pivot_df["__Total__"] = pivot_df.sum(axis=1)
                pivot_df = pivot_df.sort_values("__Total__", ascending=False)
                pivot_df = pivot_df.drop(columns="__Total__")
                st.bar_chart(pivot_df, height=500)
            else:
                sorted_df = summary_df.sort_values(by=metric_label, ascending=False)
                if include_other:
                    # Add 'Other' bar for unassigned data
                    matched_indices = set()
                    for seg in st.session_state.segments:
                        filtered_df = df.copy()
                        for j, group in enumerate(seg["groups"]):
                            logic = seg["logic"][j]
                            mask = pd.Series(True, index=filtered_df.index, dtype=bool)
                            for idx in group:
                                rule = st.session_state.rules[idx]
                                col, op, val = rule["column"], rule["operator"], rule["value"]
                                if op in ["IN", "NOT IN"]:
                                    val_list = val if isinstance(val, list) else [val]
                                    cond = filtered_df[col].isin(val_list)
                                    if op == "NOT IN":
                                        cond = ~cond
                                else:
                                    if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                        val_num = pd.to_numeric(val, errors="coerce")
                                        if op == "=":
                                            cond = filtered_df[col] == val_num
                                        elif op == "!=":
                                            cond = filtered_df[col] != val_num
                                        elif op == "<":
                                            cond = filtered_df[col] < val_num
                                        elif op == "<=":
                                            cond = filtered_df[col] <= val_num
                                        elif op == ">":
                                            cond = filtered_df[col] > val_num
                                        elif op == ">=":
                                            cond = filtered_df[col] >= val_num
                                        else:
                                            cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                    else:
                                        cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                                cond = cond.fillna(False)
                                mask = mask & cond if logic == "AND" else mask | cond
                            filtered_df = filtered_df[mask]
                            matched_indices.update(filtered_df.index)
                    unmatched_df = df.loc[~df.index.isin(matched_indices)]
                    other_val = 0
                    if not unmatched_df.empty:
                        if agg_func == "AVG" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                            other_val = unmatched_df[metric_col].mean()
                        elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                            other_val = unmatched_df[metric_col].sum()
                        elif agg_func == "COUNT":
                            other_val = unmatched_df[metric_col].count()
                        elif agg_func == "COUNTD":
                            other_val = unmatched_df[metric_col].nunique()
                    # Append to sorted_df always
                    sorted_df = pd.concat([sorted_df, pd.DataFrame([{"Segment": "Other", "Category": "All", metric_label: other_val}])], ignore_index=True)
                    # Ensure no NaN in metric column for plotting
                    sorted_df[metric_label] = sorted_df[metric_label].fillna(0)
                st.bar_chart(sorted_df.set_index("Segment")[metric_label], height=500)

            # --- Prepare table data with 'Other' handling consistent with charts ---
            table_df = summary_df.copy()
            # If include_other, add "Other" rows to the table
            if include_other:
                matched_indices = set()
                for seg in st.session_state.segments:
                    filtered_df = df.copy()
                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        mask = pd.Series(True, index=filtered_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=filtered_df.index, dtype=bool)
                        for idx in group:
                            rule = st.session_state.rules[idx]
                            col, op, val = rule["column"], rule["operator"], rule["value"]
                            if op in ["IN", "NOT IN"]:
                                val_list = val if isinstance(val, list) else [val]
                                cond = filtered_df[col].isin(val_list)
                                if op == "NOT IN":
                                    cond = ~cond
                            else:
                                if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                    val_num = pd.to_numeric(val, errors="coerce")
                                    if op == "=":
                                        cond = filtered_df[col] == val_num
                                    elif op == "!=":
                                        cond = filtered_df[col] != val_num
                                    elif op == "<":
                                        cond = filtered_df[col] < val_num
                                    elif op == "<=":
                                        cond = filtered_df[col] <= val_num
                                    elif op == ">":
                                        cond = filtered_df[col] > val_num
                                    elif op == ">=":
                                        cond = filtered_df[col] >= val_num
                                    else:
                                        cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                else:
                                    cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                            cond = cond.fillna(False)
                            mask = mask & cond if logic == "AND" else mask | cond
                        filtered_df = filtered_df[mask]
                        matched_indices.update(filtered_df.index)
                unmatched_df = df.loc[~df.index.isin(matched_indices)]
                # For stratified: group "Other" by stratify_by, else single "Other"
                if stratify_by and stratify_by in df.columns:
                    unmatched_df = unmatched_df.copy()
                    unmatched_df[stratify_by] = unmatched_df[stratify_by].astype(str)
                    if top_10_only:
                        top10 = unmatched_df[stratify_by].value_counts().nlargest(10).index.tolist()
                        unmatched_df[stratify_by] = unmatched_df[stratify_by].where(unmatched_df[stratify_by].isin(top10), "Other")
                    for cat in unmatched_df[stratify_by].unique():
                        sub_df = unmatched_df[unmatched_df[stratify_by] == cat]
                        value = np.nan
                        if not sub_df.empty:
                            if agg_func == "AVG" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                value = sub_df[metric_col].mean()
                            elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(sub_df[metric_col]):
                                value = sub_df[metric_col].sum()
                            elif agg_func == "COUNT":
                                value = sub_df[metric_col].count()
                            elif agg_func == "COUNTD":
                                value = sub_df[metric_col].nunique()
                        # Append "Other" row for this stratification value
                        table_df = pd.concat([table_df, pd.DataFrame([{"Segment": "Other", "Category": cat, metric_label: value}])], ignore_index=True)
                else:
                    value = np.nan
                    if not unmatched_df.empty:
                        if agg_func == "AVG" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                            value = unmatched_df[metric_col].mean()
                        elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                            value = unmatched_df[metric_col].sum()
                        elif agg_func == "COUNT":
                            value = unmatched_df[metric_col].count()
                        elif agg_func == "COUNTD":
                            value = unmatched_df[metric_col].nunique()
                    table_df = pd.concat([table_df, pd.DataFrame([{"Segment": "Other", "Category": "All", metric_label: value}])], ignore_index=True)

            # Update metric column label to reflect aggregation
            table_df = table_df.rename(columns={metric_label: f"{agg_func}({metric_col})"})

            with st.expander("View Table"):
                st.dataframe(table_df, use_container_width=True)

            # --- Pie chart (uses shared "Include 'Other'" checkbox) ---
            st.markdown("---")
            st.subheader("Segment Contribution (Pie Chart)")

            # Prepare pie_data: one row per segment, optionally add "Other"
            pie_data = summary_df[summary_df["Category"] == "All"].copy()

            if include_other:
                matched_indices = set()
                for seg in st.session_state.segments:
                    filtered_df = df.copy()
                    for j, group in enumerate(seg["groups"]):
                        logic = seg["logic"][j]
                        mask = pd.Series(True, index=filtered_df.index, dtype=bool) if logic == "AND" else pd.Series(False, index=filtered_df.index, dtype=bool)
                        for idx in group:
                            rule = st.session_state.rules[idx]
                            col, op, val = rule["column"], rule["operator"], rule["value"]
                            if op in ["IN", "NOT IN"]:
                                val_list = val if isinstance(val, list) else [val]
                                cond = filtered_df[col].isin(val_list)
                                if op == "NOT IN":
                                    cond = ~cond
                            else:
                                if pd.api.types.is_numeric_dtype(filtered_df[col]):
                                    val_num = pd.to_numeric(val, errors="coerce")
                                    if op == "=":
                                        cond = filtered_df[col] == val_num
                                    elif op == "!=":
                                        cond = filtered_df[col] != val_num
                                    elif op == "<":
                                        cond = filtered_df[col] < val_num
                                    elif op == "<=":
                                        cond = filtered_df[col] <= val_num
                                    elif op == ">":
                                        cond = filtered_df[col] > val_num
                                    elif op == ">=":
                                        cond = filtered_df[col] >= val_num
                                    else:
                                        cond = pd.Series(False, index=filtered_df.index, dtype=bool)
                                else:
                                    cond = filtered_df[col].astype(str).eq(str(val)) if op == "=" else filtered_df[col].astype(str).ne(str(val))
                            cond = cond.fillna(False)
                            mask = mask & cond if logic == "AND" else mask | cond
                        filtered_df = filtered_df[mask]
                    matched_indices.update(filtered_df.index)
                unmatched_df = df.loc[~df.index.isin(matched_indices)]
                other_val = np.nan
                if not unmatched_df.empty:
                    if agg_func == "AVG" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                        other_val = unmatched_df[metric_col].mean()
                    elif agg_func == "SUM" and pd.api.types.is_numeric_dtype(unmatched_df[metric_col]):
                        other_val = unmatched_df[metric_col].sum()
                    elif agg_func == "COUNT":
                        other_val = unmatched_df[metric_col].count()
                    elif agg_func == "COUNTD":
                        other_val = unmatched_df[metric_col].nunique()
                    pie_data = pd.concat([pie_data, pd.DataFrame([{"Segment": "Other", metric_label: other_val}])], ignore_index=True)
            if px:
                st.plotly_chart(
                    px.pie(pie_data, names="Segment", values=metric_label, title="Segment Size by Selected Metric"),
                    use_container_width=True
                )