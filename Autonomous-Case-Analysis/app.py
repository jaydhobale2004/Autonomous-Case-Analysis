from __future__ import annotations

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import List

import streamlit as st

from services.case_pipeline import CasePipeline, PipelineResult
from services.legal_search import LegalSearchService, SearchError
from services.rag_store import RAGStore
from utils.text_extraction import extract_text_from_upload


st.set_page_config(
    page_title="Automated Legal Case Analysis",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent

JURISDICTION_SOURCES = {
    "India": ("India Code", "indiacode.nic.in", "#f59e0b"),
    "United States": ("GovInfo API", "govinfo.gov", "#3b82f6"),
    "Ireland": ("Irish Statute Book", "irishstatutebook.ie", "#10b981"),
    "General": ("India Code + Irish Statute Book + GovInfo", "all databases", "#8b5cf6"),
}


@st.cache_resource
def get_rag_store(api_key: str) -> RAGStore:
    return RAGStore(api_key=api_key)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_law_preview(query: str, jurisdiction: str, govinfo_key: str) -> list:
    try:
        return LegalSearchService(govinfo_api_key=govinfo_key).search(
            query or "law statute criminal civil procedure", jurisdiction, limit=4
        )
    except Exception:
        return []


# ──────────────────────────────────────────────────────────────────────────────
# Styles
# ──────────────────────────────────────────────────────────────────────────────

def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');

        /* ── global ── */
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        .stApp {
            background: linear-gradient(160deg, #0f172a 0%, #1e293b 40%, #0f1f3d 100%);
            min-height: 100vh;
        }
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

        /* ── sidebar ── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #020817 0%, #0c1628 100%);
            border-right: 1px solid rgba(199,160,60,0.25);
        }
        [data-testid="stSidebar"] * { color: #cbd5e1 !important; }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 { color: #c7a03c !important; }
        [data-testid="stSidebar"] .stTextInput input {
            background: #1e293b !important;
            border: 1px solid #334155 !important;
            color: #f1f5f9 !important;
            border-radius: 6px !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background: rgba(199,160,60,0.08);
            border: 1px solid rgba(199,160,60,0.2);
            border-radius: 8px;
            padding: 8px;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #fbbf24 !important; }

        /* ── hero banner ── */
        .hero-banner {
            background: linear-gradient(135deg, rgba(199,160,60,0.12) 0%, rgba(15,23,42,0.9) 60%);
            border: 1px solid rgba(199,160,60,0.35);
            border-radius: 12px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.2rem;
            backdrop-filter: blur(6px);
        }
        .hero-title {
            font-family: 'Playfair Display', serif;
            font-size: 2rem;
            font-weight: 700;
            color: #fbbf24;
            margin: 0;
            letter-spacing: 0.02em;
        }
        .hero-sub {
            color: #94a3b8;
            margin: 0.35rem 0 0.9rem 0;
            font-size: 0.95rem;
        }
        .badge-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.4rem; }
        .badge {
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .badge-gold  { background: rgba(199,160,60,0.18); color: #fbbf24; border: 1px solid rgba(199,160,60,0.4); }
        .badge-blue  { background: rgba(59,130,246,0.18); color: #93c5fd; border: 1px solid rgba(59,130,246,0.4); }
        .badge-red   { background: rgba(220,38,38,0.18);  color: #fca5a5; border: 1px solid rgba(220,38,38,0.4); }
        .badge-green { background: rgba(5,150,105,0.18);  color: #6ee7b7; border: 1px solid rgba(5,150,105,0.4); }
        .badge-purple{ background: rgba(124,58,237,0.18); color: #c4b5fd; border: 1px solid rgba(124,58,237,0.4); }

        /* ── panel cards ── */
        .panel-card {
            background: rgba(15,23,42,0.82);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 10px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.7rem;
            backdrop-filter: blur(4px);
        }
        .panel-card-gold   { border-left: 3px solid #c7a03c; }
        .panel-card-red    { border-left: 3px solid #ef4444; }
        .panel-card-blue   { border-left: 3px solid #3b82f6; }
        .panel-card-purple { border-left: 3px solid #8b5cf6; }
        .panel-card-green  { border-left: 3px solid #10b981; }
        .panel-card-amber  { border-left: 3px solid #f59e0b; }

        .card-label {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.3rem;
        }
        .card-content { color: #e2e8f0; font-size: 0.9rem; line-height: 1.6; }

        /* ── section headers ── */
        .section-header {
            font-family: 'Playfair Display', serif;
            font-size: 1.05rem;
            color: #c7a03c;
            border-bottom: 1px solid rgba(199,160,60,0.25);
            padding-bottom: 0.35rem;
            margin-bottom: 0.75rem;
            letter-spacing: 0.04em;
        }

        /* ── search source tag ── */
        .search-source {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 0.78rem;
            color: #94a3b8;
            margin-bottom: 0.6rem;
        }
        .source-dot {
            width: 8px; height: 8px;
            border-radius: 50%;
            display: inline-block;
        }

        /* ── law preview card ── */
        .law-preview-card {
            background: rgba(30,41,59,0.7);
            border: 1px solid rgba(199,160,60,0.2);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.5rem;
        }
        .law-preview-title { color: #fbbf24; font-weight: 600; font-size: 0.88rem; }
        .law-preview-meta  { color: #64748b; font-size: 0.75rem; margin-top: 2px; }
        .law-preview-snip  { color: #94a3b8; font-size: 0.82rem; margin-top: 5px; line-height: 1.5; }

        /* ── history card ── */
        .history-card {
            background: rgba(30,41,59,0.6);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            margin-bottom: 0.5rem;
        }
        .history-q  { color: #93c5fd; font-size: 0.85rem; font-weight: 500; }
        .history-j  { color: #94a3b8; font-size: 0.8rem;  margin-top: 3px; }
        .history-conf { font-size: 0.72rem; color: #64748b; margin-top: 4px; }

        /* ── confidence meter ── */
        .conf-bar-wrap {
            background: rgba(255,255,255,0.06);
            border-radius: 100px;
            height: 8px;
            margin: 6px 0;
            overflow: hidden;
        }
        .conf-bar { height: 100%; border-radius: 100px; transition: width 0.4s; }

        /* ── contradiction item ── */
        .contradiction-item {
            background: rgba(239,68,68,0.08);
            border-left: 3px solid #ef4444;
            border-radius: 0 6px 6px 0;
            padding: 7px 10px;
            margin-bottom: 6px;
            color: #fca5a5;
            font-size: 0.87rem;
        }

        /* ── agent pipeline ── */
        .agent-step {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 10px;
            background: rgba(255,255,255,0.03);
            border-radius: 6px;
            margin-bottom: 4px;
            font-size: 0.83rem;
            color: #94a3b8;
        }
        .agent-dot {
            width: 7px; height: 7px;
            border-radius: 50%;
            flex-shrink: 0;
        }

        /* ── tabs ── */
        [data-testid="stTabs"] button {
            color: #64748b !important;
            font-size: 0.85rem !important;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #fbbf24 !important;
            border-bottom-color: #fbbf24 !important;
        }

        /* ── metric overrides (main area) ── */
        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 8px;
            padding: 10px 12px !important;
        }
        [data-testid="stMetricValue"] { color: #fbbf24 !important; }
        [data-testid="stMetricLabel"] { color: #64748b !important; }

        /* ── inputs / selectbox (main area) ── */
        .stTextArea textarea, .stSelectbox select {
            background: rgba(30,41,59,0.8) !important;
            border: 1px solid rgba(199,160,60,0.3) !important;
            color: #e2e8f0 !important;
            border-radius: 8px !important;
        }
        .stTextArea label, .stSelectbox label { color: #94a3b8 !important; }

        /* ── primary button ── */
        .stButton button[kind="primary"] {
            background: linear-gradient(135deg, #b7892a 0%, #c7a03c 100%) !important;
            border: none !important;
            color: #0f172a !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            letter-spacing: 0.03em !important;
        }
        .stButton button[kind="primary"]:hover {
            background: linear-gradient(135deg, #c7a03c 0%, #d4af37 100%) !important;
        }

        /* ── file uploader ── */
        [data-testid="stFileUploader"] {
            background: rgba(30,41,59,0.5) !important;
            border: 1px dashed rgba(199,160,60,0.3) !important;
            border-radius: 8px !important;
        }

        /* ── expander ── */
        [data-testid="stExpander"] {
            background: rgba(15,23,42,0.6) !important;
            border: 1px solid rgba(255,255,255,0.07) !important;
            border-radius: 8px !important;
        }
        [data-testid="stExpander"] summary { color: #94a3b8 !important; }

        /* ── success / warning / error ── */
        [data-testid="stAlert"] { border-radius: 8px !important; }

        /* scrollbar */
        ::-webkit-scrollbar { width: 5px; }
        ::-webkit-scrollbar-track { background: #0f172a; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────────────────────

def init_state() -> None:
    for key, default in [
        ("history", []),
        ("last_result", None),
        ("uploaded_context", []),
        ("nvidia_api_key", ""),
        ("govinfo_api_key", ""),
        ("jurisdiction", "India"),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar(jurisdiction: str) -> tuple[str, str, RAGStore]:
    with st.sidebar:
        st.markdown(
            '<p style="font-family:Playfair Display,serif;font-size:1.3rem;'
            'color:#c7a03c;margin:0 0 0.1rem 0;font-weight:700;">⚖ Automated Legal Case Analysis</p>'
            '<p style="color:#475569;font-size:0.75rem;margin:0 0 1rem 0;">Powered by NVIDIA NIM</p>',
            unsafe_allow_html=True,
        )

        # ── API key setup ──────────────────────────────────────────────
        st.markdown(
            '<div class="section-header">Step 1 — NVIDIA API Key</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="color:#64748b;font-size:0.78rem;margin:0 0 0.5rem 0;">'
            '1. Go to <b style="color:#93c5fd;">build.nvidia.com</b><br>'
            '2. Sign up / Log in (free)<br>'
            '3. Click <b style="color:#93c5fd;">Get API Key</b><br>'
            '4. Copy your <b style="color:#93c5fd;">nvapi-...</b> key and paste below</p>',
            unsafe_allow_html=True,
        )
        key = st.text_input(
            "NVIDIA API Key",
            value=st.session_state.nvidia_api_key,
            type="password",
            placeholder="nvapi-xxxxxxxxxxxxxxxx",
            label_visibility="collapsed",
        )
        st.session_state.nvidia_api_key = key
        if key:
            st.markdown(
                '<div style="color:#10b981;font-size:0.8rem;padding:4px 0;">Key saved — ready to run</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="color:#f59e0b;font-size:0.8rem;padding:4px 0;">Paste your key above to begin</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── GovInfo API key ─────────────────────────────────────────────
        st.markdown(
            '<div class="section-header">GovInfo API Key <span style="font-size:0.68rem;color:#475569;">(United States / General only)</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="color:#64748b;font-size:0.78rem;margin:0 0 0.5rem 0;">'
            '1. Go to <b style="color:#93c5fd;">govinfo.gov/api-signup</b><br>'
            '2. Fill in your name &amp; email — key arrives instantly<br>'
            '3. Paste it below (only needed for US jurisdiction)</p>',
            unsafe_allow_html=True,
        )
        govinfo_key = st.text_input(
            "GovInfo API Key",
            value=st.session_state.govinfo_api_key,
            type="password",
            placeholder="your-govinfo-key",
            label_visibility="collapsed",
        )
        st.session_state.govinfo_api_key = govinfo_key
        if govinfo_key:
            st.markdown(
                '<div style="color:#10b981;font-size:0.8rem;padding:4px 0;">GovInfo key saved</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="color:#475569;font-size:0.78rem;padding:4px 0;">Not needed for India or Ireland</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── legal search sources ────────────────────────────────────────
        st.markdown('<div class="section-header">Step 2 — Legal Databases</div>', unsafe_allow_html=True)
        src_name, src_url, src_color = JURISDICTION_SOURCES.get(jurisdiction, JURISDICTION_SOURCES["General"])
        st.markdown(
            f'<div class="search-source">'
            f'<span class="source-dot" style="background:{src_color};"></span>'
            f'<b style="color:#e2e8f0;">{src_name}</b>'
            f'<span style="color:#475569;">•</span>'
            f'<span>{src_url}</span>'
            f'</div>'
            f'<p style="color:#475569;font-size:0.75rem;margin:0 0 0.4rem 0;">'
            f'Queries are sent live to this database on every analysis and law preview.</p>',
            unsafe_allow_html=True,
        )

        with st.expander("All database sources", expanded=False):
            st.markdown(
                """
                <div style="font-size:0.78rem;color:#64748b;line-height:1.9;">
                <b style="color:#fbbf24;">India</b> — India Code (indiacode.nic.in)<br>
                &nbsp;&nbsp;Web search · HTML scraping · no key needed<br><br>
                <b style="color:#93c5fd;">United States</b> — GovInfo API (api.govinfo.gov)<br>
                &nbsp;&nbsp;REST API · US Code (USCODE) · requires free key<br><br>
                <b style="color:#10b981;">Ireland</b> — Irish Statute Book (irishstatutebook.ie)<br>
                &nbsp;&nbsp;Web search · ELI statute links · no key needed<br><br>
                <b style="color:#c4b5fd;">General</b> — All three databases combined<br>
                &nbsp;&nbsp;Results merged from India, Ireland &amp; US sources
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ── RAG memory stats ────────────────────────────────────────────
        rag = get_rag_store(key)
        counts = rag.counts
        st.markdown('<div class="section-header">Memory (RAG Store)</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Case runs", counts.get("run", 0))
        c2.metric("Doc chunks", counts.get("doc", 0))
        c3, c4 = st.columns(2)
        c3.metric("Laws saved", counts.get("law", 0))
        c4.metric("Insights", counts.get("insight", 0))

        recent = rag.recent_questions(4)
        if recent:
            st.markdown('<p style="color:#475569;font-size:0.75rem;margin:0.6rem 0 0.3rem 0;">Recent questions</p>', unsafe_allow_html=True)
            for q in recent:
                st.markdown(
                    f'<div style="color:#64748b;font-size:0.76rem;padding:2px 0;">'
                    f'› {q[:65]}{"…" if len(q) > 65 else ""}</div>',
                    unsafe_allow_html=True,
                )

        insights = rag.recent_insights(jurisdiction, n=2)
        if insights:
            st.divider()
            st.markdown(
                f'<p style="color:#c7a03c;font-size:0.8rem;font-weight:600;margin:0 0 0.4rem 0;">'
                f'Learned Insights — {jurisdiction}</p>',
                unsafe_allow_html=True,
            )
            for ins in insights:
                with st.expander(ins[:55] + "…", expanded=False):
                    st.markdown(f'<div style="color:#94a3b8;font-size:0.82rem;">{ins}</div>', unsafe_allow_html=True)

    return key, govinfo_key, rag


# ──────────────────────────────────────────────────────────────────────────────
# File upload
# ──────────────────────────────────────────────────────────────────────────────

def save_uploaded_files(files: List[BytesIO]) -> List[dict]:
    contexts = []
    for file in files:
        content = file.getvalue()
        text = extract_text_from_upload(file.name, content)
        contexts.append({"filename": file.name, "size": len(content), "text": text})
    return contexts


# ──────────────────────────────────────────────────────────────────────────────
# Left column — uploads + history
# ──────────────────────────────────────────────────────────────────────────────

def render_left_col() -> None:
    st.markdown('<div class="section-header">Case Files</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop pleadings, FIRs, witness notes, statutes, or judgments",
        accept_multiple_files=True,
        type=["txt", "md", "pdf", "docx"],
        label_visibility="collapsed",
    )
    if uploaded_files:
        st.session_state.uploaded_context = save_uploaded_files(uploaded_files)
        st.success(f"{len(st.session_state.uploaded_context)} file(s) extracted and ready.")

    if st.session_state.uploaded_context:
        st.markdown('<p style="color:#64748b;font-size:0.78rem;margin:0.5rem 0 0.3rem 0;">Loaded files</p>', unsafe_allow_html=True)
        for f in st.session_state.uploaded_context:
            st.markdown(
                f'<div class="panel-card panel-card-gold" style="padding:0.5rem 0.8rem;">'
                f'<span style="color:#fbbf24;font-size:0.82rem;font-weight:600;">{f["filename"]}</span>'
                f'<span style="color:#475569;font-size:0.75rem;margin-left:8px;">{f["size"]:,} bytes</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-header" style="margin-top:1.2rem;">Session History</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.markdown('<div style="color:#475569;font-size:0.83rem;padding:8px 0;">No questions asked yet.</div>', unsafe_allow_html=True)
        return
    for entry in reversed(st.session_state.history[-6:]):
        conf = entry["result"].confidence_score
        conf_color = "#10b981" if conf >= 75 else ("#f59e0b" if conf >= 55 else "#ef4444")
        st.markdown(
            f'<div class="history-card">'
            f'<div class="history-q">{entry["question"][:90]}{"…" if len(entry["question"]) > 90 else ""}</div>'
            f'<div class="history-j">{entry["result"].judgment_summary[:100]}…</div>'
            f'<div class="history-conf" style="color:{conf_color};">Confidence: {conf}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Live law preview
# ──────────────────────────────────────────────────────────────────────────────

def render_law_preview(question: str, jurisdiction: str, govinfo_key: str) -> None:
    src_name, src_url, _ = JURISDICTION_SOURCES.get(jurisdiction, JURISDICTION_SOURCES["General"])
    st.markdown(
        f'<div class="section-header">Live Laws — {jurisdiction} '
        f'<span style="font-size:0.7rem;font-weight:400;color:#475569;">'
        f'via {src_name}</span></div>',
        unsafe_allow_html=True,
    )
    with st.spinner(f"Querying {src_url}…"):
        laws = fetch_law_preview(question, jurisdiction, govinfo_key)
    if not laws:
        st.markdown('<div style="color:#475569;font-size:0.82rem;">No preview available — database may be unreachable.</div>', unsafe_allow_html=True)
        return
    for item in laws:
        st.markdown(
            f'<div class="law-preview-card">'
            f'<div class="law-preview-title">{item.title}</div>'
            f'<div class="law-preview-meta">{item.source}</div>'
            f'<div class="law-preview-snip">{item.snippet}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<a href="{item.url}" target="_blank" style="font-size:0.75rem;color:#60a5fa;">View source</a>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Results
# ──────────────────────────────────────────────────────────────────────────────

def _confidence_bar(score: int) -> str:
    color = "#10b981" if score >= 75 else ("#f59e0b" if score >= 55 else "#ef4444")
    return (
        f'<div class="conf-bar-wrap">'
        f'<div class="conf-bar" style="width:{score}%;background:{color};"></div>'
        f'</div>'
    )


def render_results(result: PipelineResult | None) -> None:
    st.markdown('<div class="section-header">Court Ruling</div>', unsafe_allow_html=True)
    if not result:
        st.markdown(
            '<div style="color:#475569;font-size:0.87rem;padding:1rem 0;">'
            'Run the analysis to see the full ruling here.</div>',
            unsafe_allow_html=True,
        )
        return

    tabs = st.tabs(["Answer", "Prosecution", "Defense", "Contradictions", "Judgment", "Laws"])

    with tabs[0]:
        st.markdown(
            f'<div class="panel-card panel-card-gold">'
            f'<div class="card-label">Legal Answer</div>'
            f'<div class="card-content">{result.answer_summary}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tabs[1]:
        st.markdown(
            f'<div class="panel-card panel-card-red">'
            f'<div class="card-label">Prosecution Argument</div>'
            f'<div class="card-content">{result.prosecution_argument}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tabs[2]:
        st.markdown(
            f'<div class="panel-card panel-card-blue">'
            f'<div class="card-label">Defense Argument</div>'
            f'<div class="card-content">{result.defense_argument}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tabs[3]:
        if result.contradictions:
            for item in result.contradictions:
                st.markdown(
                    f'<div class="contradiction-item">{item}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="panel-card panel-card-green">'
                '<div class="card-content" style="color:#6ee7b7;">No contradictions detected.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with tabs[4]:
        conf = result.confidence_score
        conf_color = "#10b981" if conf >= 75 else ("#f59e0b" if conf >= 55 else "#ef4444")
        st.markdown(
            f'<div class="panel-card panel-card-purple">'
            f'<div class="card-label">Judgment</div>'
            f'<div class="card-content">{result.judgment_summary}</div>'
            f'<div style="margin-top:0.7rem;">'
            f'<span style="color:#64748b;font-size:0.75rem;">Confidence</span>'
            f'<span style="color:{conf_color};font-size:0.82rem;font-weight:700;margin-left:8px;">{conf}%</span>'
            f'{_confidence_bar(conf)}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="panel-card panel-card-amber">'
            f'<div class="card-label">Recommended Next Step</div>'
            f'<div class="card-content">{result.recommended_action}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tabs[5]:
        if not result.legal_results:
            st.warning("No legal results returned.")
        for item in result.legal_results:
            st.markdown(
                f'<div class="law-preview-card">'
                f'<div class="law-preview-title">{item.title}</div>'
                f'<div class="law-preview-meta">{item.source}</div>'
                f'<div class="law-preview-snip">{item.snippet}</div>'
                f'</div>'
                f'<a href="{item.url}" target="_blank" style="font-size:0.75rem;color:#60a5fa;">View source</a>',
                unsafe_allow_html=True,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Right column — insights panel
# ──────────────────────────────────────────────────────────────────────────────

def render_right_col(result: PipelineResult | None) -> None:
    st.markdown('<div class="section-header">Insights</div>', unsafe_allow_html=True)
    if not result:
        st.markdown('<div style="color:#475569;font-size:0.83rem;">Insights appear after your first analysis.</div>', unsafe_allow_html=True)
    else:
        conf = result.confidence_score
        col1, col2 = st.columns(2)
        col1.metric("Confidence", f"{conf}%")
        col2.metric("Legal Hits", len(result.legal_results))
        col3, col4 = st.columns(2)
        col3.metric("Contradictions", len(result.contradictions))
        col4.metric("Follow-ups", len(result.follow_up_questions))

        st.markdown(
            f'<div class="panel-card" style="margin-top:0.8rem;">'
            f'<div class="card-label">Case Context</div>'
            f'<div class="card-content" style="font-size:0.78rem;">{result.case_context[:300]}{"…" if len(result.case_context) > 300 else ""}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if result.follow_up_questions:
            st.markdown('<div class="card-label" style="margin-top:0.8rem;">Follow-up Questions</div>', unsafe_allow_html=True)
            for q in result.follow_up_questions:
                st.markdown(
                    f'<div style="color:#93c5fd;font-size:0.82rem;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05);">› {q}</div>',
                    unsafe_allow_html=True,
                )

    if result:
        with st.expander("Raw JSON Snapshot", expanded=False):
            st.json(asdict(result))


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    init_state()
    inject_styles()

    api_key, govinfo_key, rag = render_sidebar(st.session_state.jurisdiction)

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">⚖ Automated Legal Case Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, center_col, right_col = st.columns([1.1, 1.6, 1.0], gap="large")

    with left_col:
        render_left_col()

    with center_col:
        st.markdown('<div class="section-header">Ask the Court</div>', unsafe_allow_html=True)

        question = st.text_area(
            "question",
            placeholder="Which statutory provisions apply if the accused claims self-defense?",
            height=110,
            label_visibility="collapsed",
        )

        jcol1, jcol2 = st.columns([1.4, 1])
        with jcol1:
            _jur_options = ["India", "United States", "Ireland", "General"]
            jurisdiction = st.selectbox(
                "Jurisdiction",
                options=_jur_options,
                index=_jur_options.index(st.session_state.jurisdiction)
                      if st.session_state.jurisdiction in _jur_options else 0,
                label_visibility="collapsed",
            )
            st.session_state.jurisdiction = jurisdiction
        with jcol2:
            src_name, _, src_color = JURISDICTION_SOURCES.get(jurisdiction, JURISDICTION_SOURCES["General"])
            st.markdown(
                f'<div style="padding:8px 0 0 4px;">'
                f'<span class="source-dot" style="background:{src_color};"></span>'
                f'<span style="color:#64748b;font-size:0.78rem;margin-left:6px;">via {src_name}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        render_law_preview(question, jurisdiction, govinfo_key)

        run_clicked = st.button(
            "Run Courtroom Analysis",
            type="primary",
            use_container_width=True,
        )

        if run_clicked:
            if not question.strip():
                st.warning("Enter a question before running.")
            elif not api_key:
                st.warning("Paste your NVIDIA API key in the sidebar (Step 1) to run the analysis.")
            else:
                try:
                    with st.spinner(
                        "Retrieving memory · Running prosecution & defense agents · Rendering judgment · Evolving…"
                    ):
                        result = CasePipeline(api_key=api_key, rag_store=rag, govinfo_api_key=govinfo_key).run(
                            question=question,
                            uploaded_context=st.session_state.uploaded_context,
                            jurisdiction=jurisdiction,
                        )
                    st.session_state.last_result = result
                    st.session_state.history.append({"question": question, "result": result})
                    st.success("Analysis complete — insight saved to memory.")
                    st.rerun()
                except SearchError as exc:
                    st.error(f"Legal search failed: {exc}")
                except Exception as exc:
                    st.error(f"Processing issue: {exc}")

        render_results(st.session_state.last_result)

    with right_col:
        render_right_col(st.session_state.last_result)


if __name__ == "__main__":
    main()
