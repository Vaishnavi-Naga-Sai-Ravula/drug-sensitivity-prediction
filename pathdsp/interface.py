"""Presentation and catalogue search for PathDSP Lab."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from .cell_context import (
    available_cancer_lineages,
    cell_annotation,
    cell_search_blob,
    filter_cells_by_cancer,
)
from .data import CrossSourceDatasetView, normalize_id

def apply_theme():
    from .intro import replay_intro
    brand,theme,motion,replay=st.columns([5,1.25,1.4,1.15],vertical_alignment="center")
    brand.markdown('<div class="lab-brand"><span class="brand-symbol">✧</span><div><strong>BIOVYRA</strong><small>COMPUTATIONAL ONCOLOGY STUDIO</small></div></div>',unsafe_allow_html=True)
    choices={'default':'Default (Dark)','dark':'Dark','light':'Light'}
    st.session_state.setdefault("theme_choice",st.session_state.get("_theme_preference","default"))
    def save_theme():
        st.session_state["_theme_preference"]=st.session_state["theme_choice"]
    choice=theme.selectbox("Theme",list(choices),format_func=choices.__getitem__,key="theme_choice",on_change=save_theme)
    dark=choice!='light'
    st.session_state['dark_mode']=dark
    motion.toggle("Reduce motion",value=st.session_state.get("reduce_motion",False),key="reduce_motion")
    replay.button("Replay Intro",key="replay_intro",on_click=replay_intro)
    tokens={
        "bg":"#060f1c","surface":"#0c1d2d","raised":"#132b40","ink":"#eef7fc","muted":"#9ebad0",
        "line":"#24475d","accent":"#5df2c8","accent2":"#6eb6ff","accent3":"#a78bfa","accentink":"#042922","field":"#0f2538","hero":"#081826",
        "glow":"rgba(93,242,200,0.18)","glow2":"rgba(110,182,255,0.14)","shadow":"rgba(0,8,18,0.46)","grid":"rgba(120,196,214,0.045)"
    } if dark else {
        "bg":"#f4f8fc","surface":"#ffffff","raised":"#ebf4f9","ink":"#0d2538","muted":"#446377",
        "line":"#c5dae6","accent":"#0a857a","accent2":"#2563d0","accent3":"#6d4fd6","accentink":"#ffffff","field":"#f7fbfe","hero":"#e5f3f7",
        "glow":"rgba(14,175,158,0.17)","glow2":"rgba(86,120,235,0.13)","shadow":"rgba(14,42,66,0.09)","grid":"rgba(20,90,120,0.042)"
    }
    variables=':root{'+''.join('--lab-'+key+':'+value+';' for key,value in tokens.items())+'color-scheme:'+('dark' if dark else 'light')+'}'
    css=(Path(__file__).resolve().parents[1]/'ui/lab.css').read_text(encoding='utf-8')
    if not dark:
        # Streamlit's configured native dark theme paints dataframe cells on a canvas.
        css+='[data-testid="stDataFrame"] canvas{filter:grayscale(1) invert(1) contrast(1.13)!important}'
    reduced='*{animation:none!important;transition:none!important;scroll-behavior:auto!important}' if st.session_state.get('reduce_motion') else ''
    st.markdown('<style>'+variables+css+reduced+'</style>',unsafe_allow_html=True)


def molecular_intro(page="Overview"):
    """A responsive local illustration; no CDN, external structures or user HTML."""
    copy = {
        "Predict": ("From pathways to predictions.", "Find a drug–cell pair, run real-time inference with MC stability & PDF reports, rank wet-lab candidates, and inspect SHAP."),
        "Explorer": ("Search 48,334 benchmark pairs.", "Filter every measured GDSC and CCLE pair by drug, cell line, or cancer tissue, and launch directly into live inference."),
        "Evaluation": ("Evidence before confidence.", "Separate development fit, held-out performance, cross-study transfer, and verified 10-fold CV research benchmarks."),
        "Explainability": ("Understand the model’s reasoning.", "Explore in 3D how chemical fingerprints and cancer pathway enrichment drive every response estimate."),
        "History": ("Your persistent research archive.", "Review, filter, and export every saved prediction, ranking, and multi-comparison stored in your SQLite workspace."),
        "Methods & deploy": ("Built on transparent science.", "Inspect the neural architecture, API contracts, validation limits, and reproducible deployment workflow."),
    }
    compact = page != "Overview"
    config = {"dark": st.session_state.get("dark_mode", False), "reduced": st.session_state.get("reduce_motion", False), "compact": compact,
              "scene": {"Predict": "response", "Explorer": "evaluation", "Evaluation": "evaluation", "Explainability": "pathway", "History": "atlas", "Methods & deploy": "architecture"}.get(page, "dna")}
    config['data']=scene_data()
    if compact:
        config["title"], config["description"] = copy[page]
    html = (Path(__file__).resolve().parents[1] / 'ui/studio.html').read_text(encoding='utf-8')
    encoded=json.dumps(config).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    html = html.replace('/*CONFIG*/{}', encoded)
    height = 315 if compact else 720
    if hasattr(st, 'iframe'):
        st.iframe(html, width='stretch', height=height, alt='Interactive 3D scientific illustration with scene and motion controls')
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)


@st.cache_data(max_entries=1)
def scene_data():
    path=Path(__file__).resolve().parents[1]/'ui/scene_data.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def search_options(values, query):
    query = query.strip().casefold()
    return sorted((value for value in values if query in value.casefold()), key=str.casefold)

def searchable_pair(bundle, prefix):
    left, right = st.columns(2)
    drug_query = left.text_input('Search drug name', key=f'{prefix}_drug_search', placeholder='Type all or part of a drug name…')
    cell_query = right.text_input('Search cancer cell line', key=f'{prefix}_cell_search', placeholder='Type all or part of a cell-line name…')
    drugs = search_options(bundle.drug_ids, drug_query)
    cells = search_options(bundle.cell_ids, cell_query)
    left.caption(f'{len(drugs):,} matching drugs')
    right.caption(f'{len(cells):,} matching cell lines')
    if not drugs or not cells:
        st.info('No matching options. Try a shorter name or clear the search fields.')
    return drugs, cells


def catalogue_option_label(option):
    """Return the user-facing identifier without exposing its data source."""
    return str(option[1] if isinstance(option, tuple) else option)


def searchable_catalogue_options(catalogues, query, kind, *, lineage='All', cancer_type='All'):
    if kind not in ('drug', 'cell'):
        raise ValueError("Catalogue kind must be 'drug' or 'cell'.")
    field = 'drug_ids' if kind == 'drug' else 'cell_ids'
    needle = query.strip().casefold()
    source_order = [source for source in ('GDSC', 'CCLE') if source in catalogues]
    source_order.extend(sorted(source for source in catalogues if source not in source_order))
    options_by_id = {}
    for source in source_order:
        for value in getattr(catalogues[source], field):
            display_value = str(value)
            options_by_id.setdefault(display_value.strip().casefold(), display_value)
    if kind == 'cell':
        return filter_cells_by_cancer(
            options_by_id.values(),
            lineage=lineage,
            cancer_type=cancer_type,
            query=query,
        )
    return sorted(
        (value for value in options_by_id.values() if needle in value.casefold()),
        key=str.casefold,
    )


def resolve_catalogue_pair(catalogues, drug, cell):
    """Resolve same-source pairs first, then assemble a cross-source feature pair."""
    if drug is None or cell is None:
        return None, None
    drug_key, cell_key = str(drug).strip().casefold(), str(cell).strip().casefold()
    source_order = [source for source in ('GDSC', 'CCLE') if source in catalogues]
    source_order.extend(sorted(source for source in catalogues if source not in source_order))
    for source in source_order:
        bundle = catalogues[source]
        has_drug = drug_key in {str(value).strip().casefold() for value in bundle.drug_ids}
        has_cell = cell_key in {str(value).strip().casefold() for value in bundle.cell_ids}
        if has_drug and has_cell:
            return source, bundle
    drug_sources = [
        source for source in source_order
        if drug_key in {normalize_id(value) for value in catalogues[source].drug_ids}
    ]
    cell_sources = [
        source for source in source_order
        if cell_key in {normalize_id(value) for value in catalogues[source].cell_ids}
    ]
    if drug_sources and cell_sources:
        route = 'CCLE' if 'CCLE' in catalogues else source_order[0]
        return route, CrossSourceDatasetView(route, catalogues)
    return None, None


def _render_matching_tables(drugs, cells, selected_lineage, cell_query):
    """Render full-width, unclipped expandable tables of matching drugs and cancer cell lines."""
    drug_label = f"📋 View matching drugs ({len(drugs):,})"
    filter_bits = []
    if selected_lineage and selected_lineage != 'All cancer tissues':
        filter_bits.append(selected_lineage)
    if cell_query.strip():
        filter_bits.append(f'"{cell_query.strip()}"')
    suffix = f" · {' / '.join(filter_bits)}" if filter_bits else ''
    cell_label = f"🧬 View matching cancer cell lines ({len(cells):,}{suffix})"

    with st.expander(cell_label, expanded=False):
        if cells:
            rows = []
            for opt in cells:
                cid = catalogue_option_label(opt)
                meta = cell_annotation(cid)
                rows.append({
                    'Cell Line ID': cid,
                    'Cell Name': meta.get('cell_line_name', 'Unavailable'),
                    'Tissue / Lineage': meta.get('cancer_lineage', 'Unavailable'),
                    'Cancer Type': meta.get('cancer_type', 'Unavailable'),
                    'Subtype': meta.get('cancer_subtype', 'Unavailable'),
                    'OncoTree': meta.get('oncotree_code', 'Unavailable'),
                })
            cell_df = pd.DataFrame(rows)
            st.dataframe(cell_df, hide_index=True, height=min(420, 42 + 35 * len(cell_df)), width='stretch')
            st.download_button(
                f"Download matching cell lines ({len(cell_df):,} · CSV)",
                cell_df.to_csv(index=False),
                "biovyra_matching_cell_lines.csv",
                "text/csv",
                key="dl_matching_cells_csv",
            )
        else:
            st.info('No matching cancer cell lines. Try a shorter keyword or switch Tissue / Lineage to All cancer tissues.')

    with st.expander(drug_label, expanded=False):
        if drugs:
            drug_df = pd.DataFrame({'Matching Drug': [catalogue_option_label(option) for option in drugs]})
            st.dataframe(drug_df, hide_index=True, height=min(360, 42 + 35 * len(drug_df)), width='stretch')
        else:
            st.info('No matching drugs. Try a shorter name or clear the drug search field.')


def searchable_catalogue_pair(catalogues, prefix):
    left, right = st.columns(2)
    drug_query = left.text_input('Search drug name', key=f'{prefix}_drug_search', placeholder='Type all or part of a drug name…')
    cell_query = right.text_input(
        'Search cancer cell line or tissue keyword',
        key=f'{prefix}_cell_search',
        placeholder='ID, name, or cancer keyword (e.g. skin, lung, melanoma, MCF-7)…',
    )
    all_cells = searchable_catalogue_options(catalogues, '', 'cell')
    lineages = ['All cancer tissues'] + available_cancer_lineages(all_cells)
    selected_lineage = right.selectbox(
        'Filter by cancer tissue / lineage',
        lineages,
        key=f'{prefix}_cell_lineage',
    )
    drugs = searchable_catalogue_options(catalogues, drug_query, 'drug')
    cells = searchable_catalogue_options(catalogues, cell_query, 'cell', lineage=selected_lineage)
    left.caption(f"{len(drugs):,} matching drug{'' if len(drugs) == 1 else 's'}")
    right.caption(f"{len(cells):,} matching cell line{'' if len(cells) == 1 else 's'}")
    _render_matching_tables(drugs, cells, selected_lineage, cell_query)
    if not drugs or not cells:
        st.info('No matching options for one or both searches. Try a shorter name, different tissue filter, or clear the search fields.')
    return drugs, cells


def present_plot(fig):
    """Style this figure only, without changing shared Matplotlib defaults."""
    dark = st.session_state.get("dark_mode", False)
    background, foreground = ("#132e3f", "#deedf5") if dark else ("#ffffff", "#173b4c")
    fig.set_facecolor(background)
    for ax in fig.axes:
        ax.set_facecolor(background)
        ax.title.set_color(foreground)
        ax.xaxis.label.set_color(foreground)
        ax.yaxis.label.set_color(foreground)
        ax.tick_params(colors=foreground)
        for spine in ax.spines.values():
            spine.set_color("#527789" if dark else "#bed1db")
    st.pyplot(fig, clear_figure=True)
