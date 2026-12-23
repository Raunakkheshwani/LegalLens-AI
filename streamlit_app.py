"""
Streamlit frontend for LegalLens — Classy & Modern Legal AI Review Assistant.
Self-contained: calls the LangGraph pipeline directly, no separate backend
needed. Built this way so it can be deployed on Streamlit Community Cloud
alone, without a companion FastAPI service running somewhere else.

Run: streamlit run streamlit_app.py
"""
import html
import os
import sys
import traceback
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage

from document_store import get_or_build_document_store
from graph import build_graph

# Bridge Streamlit Cloud secrets into os.environ when present.
try:
    if "GROQ_API_KEY" in st.secrets and not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

st.set_page_config(
    page_title="LegalLens AI — Legal Document Review",
    layout="wide",
    initial_sidebar_state="expanded"
)

UPLOAD_DIR = "data/uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@st.cache_resource
def get_graph_app():
    # Compiled once per Streamlit server process, reused across reruns/users.
    return build_graph()


graph_app = get_graph_app()

# ---- Custom CSS: Modern, Classy Dark Luxe Theme ----
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 80% 10%, #0F1714 0%, #090D0B 50%, #050706 100%);
        color: #E2E8F0;
    }

    .brand-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 16px 24px;
        background: rgba(18, 24, 21, 0.7);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        margin-bottom: 24px;
    }

    .brand-logo-container {
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .brand-icon-box {
        background: linear-gradient(135deg, #10B981 0%, #047857 100%);
        width: 44px;
        height: 44px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        font-weight: 800;
        color: #FFFFFF;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.35);
    }

    .brand-text-main {
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, #FFFFFF 0%, #CBD5E1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }

    .brand-sub-tag {
        font-size: 11px;
        color: #10B981;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-online {
        background: rgba(16, 185, 129, 0.12);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.3);
    }
    .status-offline {
        background: rgba(239, 68, 68, 0.12);
        color: #F87171;
        border: 1px solid rgba(248, 113, 113, 0.3);
    }

    .classy-card {
        background: rgba(18, 24, 21, 0.65);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }

    .eyebrow {
        color: #10B981;
        font-size: 11px;
        letter-spacing: 2.5px;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 6px;
    }

    .hero-sub {
        color: #94A3B8;
        font-size: 15px;
        line-height: 1.6;
        margin-bottom: 16px;
    }

    .pipeline-card {
        background: rgba(22, 30, 26, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 12px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
    }

    .pipeline-card.waiting {
        border-color: rgba(255, 255, 255, 0.06);
        opacity: 0.7;
    }

    .pipeline-card.running {
        border-color: #34D399;
        background: rgba(16, 185, 129, 0.1);
        box-shadow: 0 0 20px rgba(52, 211, 153, 0.2);
    }

    .pipeline-card.done {
        border-color: rgba(52, 211, 153, 0.4);
        background: rgba(16, 185, 129, 0.04);
    }

    .step-num {
        font-family: 'JetBrains Mono', monospace;
        color: #10B981;
        font-weight: 700;
        font-size: 12px;
    }

    .step-title {
        color: #F8FAFC;
        font-weight: 700;
        font-size: 15px;
        margin-left: 8px;
    }

    .step-desc {
        color: #94A3B8;
        font-size: 13px;
        margin-top: 4px;
        line-height: 1.4;
    }

    .status-badge {
        float: right;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        padding: 3px 8px;
        border-radius: 6px;
        text-transform: uppercase;
    }

    .status-badge.waiting {
        background: rgba(255, 255, 255, 0.05);
        color: #64748B;
    }

    .status-badge.running {
        background: rgba(52, 211, 153, 0.2);
        color: #34D399;
        animation: pulse 1.5s infinite;
    }

    .status-badge.done {
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
    }

    @keyframes pulse {
        0% { opacity: 0.6; }
        50% { opacity: 1; }
        100% { opacity: 0.6; }
    }

    div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {
        background-color: rgba(15, 23, 20, 0.85) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
        font-size: 14px !important;
    }

    div[data-testid="stTextInput"] input:focus, div[data-testid="stTextArea"] textarea:focus {
        border-color: #10B981 !important;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.25) !important;
    }

    .stButton button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 24px !important;
        transition: all 0.2s ease-in-out !important;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.25) !important;
        width: 100%;
    }

    .stButton button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4) !important;
        background: linear-gradient(135deg, #34D399 0%, #10B981 100%) !important;
    }

    .doc-info-bar {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(52, 211, 153, 0.25);
        border-radius: 12px;
        padding: 14px 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 20px;
    }

    .doc-id-code {
        font-family: 'JetBrains Mono', monospace;
        color: #34D399;
        font-size: 12px;
        background: rgba(0, 0, 0, 0.3);
        padding: 3px 8px;
        border-radius: 6px;
    }

    .reviewer-banner {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(180, 83, 9, 0.08));
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 14px;
        padding: 22px;
        margin-top: 20px;
        margin-bottom: 16px;
    }

    .answer-card {
        background: rgba(15, 23, 20, 0.9);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 14px;
        padding: 24px;
        margin-top: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# ---- Session State Setup ----
for key, default in {
    "document_id": None,
    "document_path": None,
    "document_name": None,
    "pending_thread_id": None,
    "pending_query": "",
    "pending_draft": None,
    "pending_critique": None,
    "query_input": "",
    "final_answer": None,
    "history": [],
    "step_status": {
        "retrieve": "waiting",
        "draft": "waiting",
        "critique": "waiting",
        "human_review": "waiting",
        "finalize": "waiting",
    },
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

PIPELINE_STEPS = [
    ("retrieve", "Hybrid Retrieval", "Extracts clause context via Chroma vector search & BM25 keyword matching"),
    ("draft", "Grounding & Draft", "Generates an initial answer backed strictly by contract clauses"),
    ("critique", "Self-Correction & Critique", "Fact-checks claims and verifies context fidelity"),
    ("human_review", "Human Sign-off Desk", "Expert review checkpoint for judgment calls and risk flags"),
    ("finalize", "Final Audit Report", "Finalizes verified legal analysis with source grounding"),
]


def reset_pipeline_status():
    st.session_state.step_status = {k: "waiting" for k, _, _ in PIPELINE_STEPS}


def set_query(text: str):
    st.session_state.query_input = text


# ---- Top Navigation Header ----
# No separate backend to ping anymore — pipeline runs in this same process,
# so reflect whether GROQ_API_KEY is configured for LLM generation.
if os.getenv("GROQ_API_KEY"):
    status_html = '<div class="status-pill status-online">● Pipeline Ready</div>'
else:
    status_html = '<div class="status-pill status-offline">● GROQ_API_KEY Missing</div>'

st.markdown(f"""
<div class="brand-header">
    <div>
        <div class="brand-sub-tag">Legal AI Workspace</div>
        <div class="brand-text-main">LegalLens AI</div>
    </div>
    <div>
        {status_html}
    </div>
</div>
""", unsafe_allow_html=True)

# ---- Main Layout ----
left_col, right_col = st.columns([1.35, 1])

with left_col:
    # ---- 1. Document Indexing Section ----
    st.markdown('<div class="eyebrow">DOCUMENT WORKSPACE</div>', unsafe_allow_html=True)

    if st.session_state.document_id is None:
        st.markdown(
            '<div class="hero-sub">Upload a legal contract or lease agreement (PDF/TXT) to initialize hybrid indexing and automated clause audit.</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload legal contract",
            type=["pdf", "txt"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            if st.button("Index & Process Document"):
                with st.spinner("Indexing document chunks with hybrid vector store..."):
                    try:
                        safe_name = os.path.basename(uploaded_file.name)
                        save_path = os.path.join(UPLOAD_DIR, safe_name)
                        with open(save_path, "wb") as f:
                            f.write(uploaded_file.getvalue())

                        _, document_id = get_or_build_document_store(save_path)

                        st.session_state.document_id = document_id
                        st.session_state.document_path = save_path
                        st.session_state.document_name = safe_name
                        st.success(f"Successfully indexed '{safe_name}'")
                        st.rerun()
                    except Exception as e:
                        detail = f" (cause: {e.__cause__})" if e.__cause__ else ""
                        st.error(f"Indexing failed: {e}{detail}")
                        with st.expander("Show error details"):
                            st.code(f"Python: {sys.executable}\n\n{traceback.format_exc()}")
    else:
        st.markdown(f"""
        <div class="doc-info-bar">
            <div>
                <span style="font-weight: 700; color: #F8FAFC; font-size: 15px;">{html.escape(st.session_state.document_name or 'Active Contract')}</span>
                <span style="margin-left: 12px;" class="doc-id-code">ID: {st.session_state.document_id[:12]}...</span>
            </div>
            <div>
                <span style="color: #34D399; font-size: 12px; font-weight: 600;">Indexed & Ready</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([4, 1])
        with c2:
            if st.button("Change File"):
                st.session_state.document_id = None
                st.session_state.document_path = None
                st.session_state.document_name = None
                st.session_state.final_answer = None
                st.session_state.pending_thread_id = None
                reset_pipeline_status()
                st.rerun()

    # ---- 2. Question & Analysis Studio ----
    if st.session_state.document_id:
        st.markdown('<div class="eyebrow" style="margin-top: 16px;">CLAUSE AUDIT & QUERY STUDIO</div>', unsafe_allow_html=True)

        st.text_input(
            "Legal Query",
            key="query_input",
            placeholder="Ask a question (e.g. Is the security deposit clause risky for the tenant?)",
            label_visibility="collapsed",
        )

        st.caption("Suggested Legal Inquiries:")
        chip_cols = st.columns(3)
        suggestions = [
            "What is the monthly rent?",
            "Is this deposit clause risky?",
            "What is the notice period?",
        ]

        for col, sug in zip(chip_cols, suggestions):
            col.button(sug, key=f"sug_{sug}", on_click=set_query, args=(sug,))

        st.write("")
        if st.button("Run Legal Review Pipeline"):
            if not st.session_state.query_input.strip():
                st.warning("Please enter a question or click a suggestion.")
            else:
                active_query = st.session_state.query_input.strip()
                reset_pipeline_status()
                st.session_state.step_status["retrieve"] = "running"
                st.session_state.final_answer = None
                st.session_state.pending_thread_id = None

                with st.spinner("Executing RAG Pipeline & Self-Critique..."):
                    try:
                        thread_id = f"st-{uuid.uuid4().hex[:12]}"
                        thread_config = {"configurable": {"thread_id": thread_id}}
                        initial_state = {
                            "document_path": st.session_state.document_path,
                            "document_id": "",
                            "query": active_query,
                            "messages": [HumanMessage(content=active_query)],
                            "retrieved_chunks": [],
                            "draft_answer": "",
                            "critique": "",
                            "needs_revision": False,
                            "ever_needed_revision": False,
                            "loop_count": 0,
                            "final_answer": "",
                        }

                        graph_app.invoke(initial_state, config=thread_config)
                        state_snapshot = graph_app.get_state(thread_config)

                        st.session_state.step_status["retrieve"] = "done"
                        st.session_state.step_status["draft"] = "done"
                        st.session_state.step_status["critique"] = "done"

                        if state_snapshot.next:
                            st.session_state.step_status["human_review"] = "running"
                            st.session_state.pending_thread_id = thread_id
                            st.session_state.pending_query = active_query
                            st.session_state.pending_draft = state_snapshot.values["draft_answer"]
                            st.session_state.pending_critique = state_snapshot.values["critique"]
                        else:
                            st.session_state.step_status["finalize"] = "done"
                            st.session_state.final_answer = state_snapshot.values["final_answer"]
                            st.session_state.history.append({
                                "query": active_query,
                                "answer": state_snapshot.values["final_answer"],
                                "status": "Auto-Finalized",
                            })
                    except Exception as err:
                        reset_pipeline_status()
                        st.error(f"Pipeline execution failed: {err}")

    # ---- 3. Reviewer Sign-Off Desk (Human-in-the-Loop) ----
    if st.session_state.pending_thread_id:
        st.markdown("""
        <div class="reviewer-banner">
            <div class="eyebrow" style="color: #F59E0B;">EXPERT REVIEWER SIGN-OFF REQUIRED</div>
            <div style="font-size: 16px; font-weight: 700; color: #FBBF24; margin-bottom: 8px;">
                AI Draft Flagged for Human Judgment or Revision
            </div>
            <div style="font-size: 13px; color: #CBD5E1;">
                This query involves risk evaluation or triggering critique checks. Please review the AI draft below and either approve it as-is or provide a corrected legal assessment.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### AI Draft Answer")
        st.info(st.session_state.pending_draft)

        with st.expander("View AI Fact-Checker Critique & Reasoning Notes"):
            st.markdown(st.session_state.pending_critique)

        correction = st.text_area(
            "Reviewer Assessment",
            placeholder="Leave blank to approve draft as-is, or enter your modified/corrected legal assessment here...",
            label_visibility="collapsed",
            height=100,
        )

        if st.button("Sign Off & Finalize Audit"):
            with st.spinner("Finalizing audit decision..."):
                try:
                    thread_config = {"configurable": {"thread_id": st.session_state.pending_thread_id}}
                    if correction.strip():
                        graph_app.update_state(thread_config, {"draft_answer": correction.strip()})

                    result = graph_app.invoke(None, config=thread_config)

                    st.session_state.step_status["human_review"] = "done"
                    st.session_state.step_status["finalize"] = "done"
                    st.session_state.final_answer = result["final_answer"]
                    st.session_state.history.append({
                        "query": st.session_state.pending_query or st.session_state.query_input,
                        "answer": result["final_answer"],
                        "status": "Human Approved" if not correction.strip() else "Human Modified",
                    })
                    st.session_state.pending_thread_id = None
                    st.session_state.pending_query = ""
                    st.rerun()
                except Exception as ex:
                    st.error(f"Error resuming pipeline: {ex}")

    # ---- 4. Final Answer Output Card ----
    if st.session_state.final_answer and not st.session_state.pending_thread_id:
        st.markdown("""
        <div class="answer-card">
            <div class="eyebrow">FINAL AUDIT REPORT</div>
            <div style="font-size: 18px; font-weight: 700; color: #F8FAFC; margin-bottom: 12px;">Verified Legal Answer</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(st.session_state.final_answer)

with right_col:
    # ---- Pipeline Status Panel ----
    st.markdown('<div class="eyebrow">PIPELINE EXECUTION MONITOR</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 18px; font-weight: 700; color: #F8FAFC; margin-bottom: 16px;">Graph Agent Workflow</div>', unsafe_allow_html=True)

    for i, (key, title, desc) in enumerate(PIPELINE_STEPS, start=1):
        status = st.session_state.step_status[key]
        badge_label = {"waiting": "WAITING", "running": "RUNNING...", "done": "DONE"}[status]
        st.markdown(f"""
        <div class="pipeline-card {status}">
            <span class="status-badge {status}">{badge_label}</span>
            <span class="step-num">STEP {i:02d}</span>
            <div class="step-title">{title}</div>
            <div class="step-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # ---- Audit History Panel ----
    if st.session_state.history:
        st.write("")
        st.markdown('<div class="eyebrow">RECENT AUDITS IN THIS SESSION</div>', unsafe_allow_html=True)
        for idx, item in enumerate(reversed(st.session_state.history), start=1):
            with st.expander(f"{item['query'][:40]}... ({item['status']})"):
                st.markdown(f"**Query:** {item['query']}")
                st.markdown(f"**Final Answer:**\n{item['answer']}")