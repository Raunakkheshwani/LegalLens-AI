"""
LangGraph state machine for the Legal Document Review Assistant.

Flow: retrieve -> draft -> critique -> (loop back to draft if issues found) -> END
"""

import os
print("DEBUG:", os.getenv("LANGCHAIN_TRACING_V2"), os.getenv("LANGCHAIN_PROJECT"))



from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages
from gemini_llm import GeminiChatModel

##from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

from langchain_chroma import Chroma


import config 
from retriever import get_retriever

from retriever import get_retriever_for_file

from hybrid_retriever import get_hybrid_retriever_for_file
from prompts import (
    build_critique_prompt,
    build_draft_prompt,
    build_revise_prompt,
    parse_critique_response,
    validate_variants,
)
from rag_diagnostics import chunk_record, file_sha256, instrument_node

#STATE
class reviewState(TypedDict): 
    document_path: str          # NEW — path to the uploaded file for this session
    document_id: str            # NEW — filled in by retrieve_node, used for tracing/logging
    query: str
    messages: Annotated[list,add_messages]
    retrieved_chunks : list[str]
    draft_answer: str
    critique: str
    needs_revision: bool

    ## new addtion
    ever_needed_revision: bool   # NEW — tracks if revision EVER triggered, across loops
    
    loop_count: int
    final_answer: str
    diagnostics: dict  # JSON-serializable per-run observability
    prompt_variant: str          # Phase 2: legacy | grounded_v2
    critic_variant: str          # Phase 2: legacy | strict_v2
    critique_parse_status: str   # Phase 2: legacy | valid | malformed_json | invalid_schema | unsupported_evidence
    critique_verdict: str | None # Phase 2: OK | NEEDS_REVISION | None
    critique_issues: list[dict]  # Phase 2: validated critic issues
    force_human_review: bool     # Phase 2: True when structured critique cannot be validated


def get_active_variants(state: dict | None = None) -> tuple[str, str]:
    state = state or {}
    prompt_variant = state.get("prompt_variant") or os.getenv("RAG_PROMPT_VARIANT") or config.RAG_PROMPT_VARIANT
    critic_variant = state.get("critic_variant") or os.getenv("RAG_CRITIC_VARIANT") or config.RAG_CRITIC_VARIANT
    return validate_variants(prompt_variant, critic_variant)

_llm = None


def get_llm() -> GeminiChatModel:
    """Lazy-initialize GeminiChatModel so importing graph.py does not crash when GEMINI_API_KEY is unset."""
    global _llm
    api_key = os.getenv("GEMINI_API_KEY") or config.GEMINI_API_KEY
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to a .env file, environment variable, or Streamlit secrets."
        )
    if _llm is None:
        _llm = GeminiChatModel(model=config.LLM_MODEL, api_key=api_key, temperature=0.7)
    return _llm

# ---- 1b. Query classifier — PUT IT HERE ----
JUDGMENT_KEYWORDS = [
    "risk", "risky", "unfavorable", "unfair", "safe", "concerning",
    "problem", "issue", "should i", "is it okay", "red flag",
    "dangerous", "protect", "advantage", "disadvantage",
]

def is_judgment_query(query: str) -> bool:
    query_lower = query.lower()
    return any(kw in query_lower for kw in JUDGMENT_KEYWORDS)


# ---- 2. Define each Node ----
"""def retrieve_node(state: reviewState) -> dict:
    retriever= get_retriever() # retrieves the similar chunks acc to user imput query
    docs= retriever.invoke(state['query']) # save the retrieved chunks into this docs including the meta data and all
    chunks= [d.page_content for d in docs] # save the page content in the list 
    return {
        "retrieved_chunks": chunks,
        "messages" : [SystemMessage(content= f"Retrieved {len(chunks)} chunks for query : {state["query"]} ")]
    }
"""
def retrieve_node(state: reviewState) -> dict:
    """
    
    retriever, doc_id = get_retriever_for_file(state["document_path"])
    docs = retriever.invoke(state["query"])
    chunks = [d.page_content for d in docs]
    return {
        "retrieved_chunks": chunks,
        "document_id": doc_id,
        "messages": [SystemMessage(content=f"Retrieved {len(chunks)} chunks from doc={doc_id} for query: '{state['query']}'")],
    }

    """
    before_sha = file_sha256(state["document_path"])
    if config.USE_HYBRID_SEARCH:
        retriever, doc_id = get_hybrid_retriever_for_file(state["document_path"])
    else:
        retriever, doc_id = get_retriever_for_file(state["document_path"])

    docs = retriever.invoke(state["query"])
    after_sha = file_sha256(state["document_path"])
    chunks = [d.page_content for d in docs]
    selected = [chunk_record(d, i) for i, d in enumerate(docs, 1)]
    retrieval = dict(getattr(retriever, "last_diagnostics", {}) or {})
    if not config.USE_HYBRID_SEARCH:
        retrieval.update({"strategy": "vector", "top_k": config.TOP_K, "vector_results": selected})
    retrieval["selected_results"] = selected  # exact evidence passed to draft/critique
    prompt_variant, critic_variant = get_active_variants(state)
    diagnostics = {
        "document": {
            "filename": os.path.basename(state["document_path"]),
            "file_sha256_before_retrieval": before_sha,
            "file_sha256_after_retrieval": after_sha,
        },
        "configuration": {
            "llm_model": config.LLM_MODEL,
            "temperature": 0.7,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
            "hybrid": config.USE_HYBRID_SEARCH,
            "max_critique_loops": config.MAX_CRITIQUE_LOOPS,
            "prompt_variant": prompt_variant,
            "critic_variant": critic_variant,
        },
        "retrieval": retrieval,
    }
    return {
        "retrieved_chunks": chunks,
        "document_id": doc_id,
        "prompt_variant": prompt_variant,
        "critic_variant": critic_variant,
        "diagnostics": diagnostics,
        "messages": [SystemMessage(content=f"Retrieved {len(chunks)} chunks from doc={doc_id} (hybrid={config.USE_HYBRID_SEARCH}) for query: '{state['query']}'")],
    }



def draft_node(state: reviewState) -> dict:
    # so talking about the draft, the draft will obviously be generate by the llm and that we have to store and make a critique on that and for that we have to invoke the llm and for that we have a prompt which we will be sending to the llm with the RETREIVED CHUNK TO STRUCTURE AND PRECISELY RESPOND HOWEVER to generate the response draft 
    prompt_variant, _ = get_active_variants(state)
    context = "\n\n".join(state["retrieved_chunks"])
    prompt = build_draft_prompt(context, state["query"], variant=prompt_variant)
# in this prompt we collected the chunk and send them in the prompt as context for answering in better way
    response= get_llm().invoke(prompt)
    return{
        "draft_answer": response.content,
        "prompt_variant": prompt_variant,
        "messages" : [AIMessage(content=f"[Draft] {response.content} ")]
    }

def critique_node(state: reviewState) -> dict:
    _, critic_variant = get_active_variants(state)
    context = "\n\n".join(state["retrieved_chunks"])
    prompt = build_critique_prompt(context, state["query"], state["draft_answer"], variant=critic_variant)

    response = get_llm().invoke(prompt)
    parsed = parse_critique_response(response.content, context, variant=critic_variant)
    needs_revision = parsed["needs_revision"]
    force_review = state.get("force_human_review", False) or parsed["force_human_review"]

    return {
        "critique" : response.content,
        "critic_variant": critic_variant,
        "critique_parse_status": parsed["parse_status"],
        "critique_verdict": parsed["verdict"],
        "critique_issues": parsed["issues"],
        "force_human_review": force_review,
        "needs_revision" : needs_revision,
         # OR with existing value — once True, stays True for the rest of this run
        "ever_needed_revision": state.get("ever_needed_revision", False) or needs_revision,
        "messages" : [SystemMessage(content = f" [Critiqu] {response.content}")],
        # Transient parse metadata consumed by instrument_node for per-event trace
        "_critique_meta": {
            "critic_variant": critic_variant,
            "parse_status": parsed["parse_status"],
            "verdict": parsed["verdict"],
            "issues": parsed["issues"],
            "invalid_issues": parsed["invalid_issues"],
            "parse_errors": parsed["parse_errors"],
            "force_human_review": parsed["force_human_review"],
        },
    }

def revise_node(state: reviewState) -> dict:
    prompt_variant, _ = get_active_variants(state)
    context = "\n\n".join(state["retrieved_chunks"])
    prompt = build_revise_prompt(
        context,
        state["query"],
        state["draft_answer"],
        state["critique"],
        variant=prompt_variant,
    )
    
    response=get_llm().invoke(prompt)
    return {
        "draft_answer" : response.content,
        "prompt_variant": prompt_variant,
        "loop_count" : state["loop_count"] + 1,
        "messages" : [AIMessage(content = f"[Revised Draft] {response.content}")]
    }

def human_review_node(state: reviewState) -> dict:
    # By the time this node actually RUNS, the human has already
    # approved or edited state["draft_answer"] outside the graph.
    # This node just logs that a human checkpoint happened.
    reason = []
    if state.get("ever_needed_revision"):
        reason.append("critique flagged a revision during this run")
    if state.get("force_human_review"):
        reason.append(f"critic validation failed ({state.get('critique_parse_status', 'invalid')})")
    if is_judgment_query(state["query"]):
        reason.append("query requires human judgment (risk/opinion-based)")

    return {
        "messages": [SystemMessage(content=f"[Human review] Triggered because: {'; '.join(reason)}")],
    }

def final_node(state: reviewState) -> dict:
    return {
        "final_answer" : state["draft_answer"],
       "messages" : [AIMessage(content = f" [FINAL_ANSWER] {state['draft_answer']}" )]

    }

## conditional routing--- how to direct the flow of the graph and uunder what conditions 
def route_after_critique(state: reviewState) -> str:
        if state.get('needs_revision') and state['loop_count'] < config.MAX_CRITIQUE_LOOPS:
            return "revise" # this is the node name linked to node function of revise node
        requires_review = (
            state.get("ever_needed_revision", False)
            or state.get("force_human_review", False)
            or is_judgment_query(state["query"])
        )

        if requires_review:
            return "human_review"
        return "finalize"
    

# ---- 4. Build + compile with checkpointer + interrupt ----
def build_graph(interactive: bool = True):
    graph=StateGraph(reviewState)

    graph.add_node("retrieve", instrument_node("retrieve", retrieve_node))
    graph.add_node("draft", instrument_node("draft", draft_node))
    graph.add_node("critique", instrument_node("critique", critique_node))
    graph.add_node("revise", instrument_node("revise", revise_node))
    graph.add_node("human_review", instrument_node("human_review", human_review_node))
    graph.add_node("finalize", instrument_node("finalize", final_node))

    graph.add_edge(START,"retrieve")
    graph.add_edge("retrieve","draft")
    graph.add_edge("draft","critique")
# critique then revise then critique then revise then critique...loops
#critique if human review satisfy then final if revise then loops on

    graph.add_conditional_edges(
        "critique",
        route_after_critique,
        {"revise": "revise", "human_review" : "human_review", "finalize": "finalize"}
    )
    graph.add_edge("revise", "critique")
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END )

    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect("data/checkpoints.sqlite", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    if interactive:
        return graph.compile(checkpointer=checkpointer, interrupt_before=["human_review"])
    else:
        return graph.compile(checkpointer=checkpointer)

# ---- 5. Run it with real human interaction ----

if __name__== "__main__":
    app= build_graph()

    document_path = "data/raw_contracts/Rent Agreement Km 51 104.pdf"  # or make this an input() too
    user_query = input("enter your legal question about the contract")

    thread_config= {"configurable": {"thread_id": "session-1"}}

    initial_state = {
        ## first 2 new additions 
        "document_path": document_path,
        "document_id": "",  # filled in by retrieve_node

        "query": user_query,
        "messages": [HumanMessage(content=user_query)],
        "retrieved_chunks": [],
        "draft_answer": "",
        "critique": "",
        "needs_revision": False,

         "ever_needed_revision": False,   # NEW

        "loop_count": 0,
        "final_answer": ""
    }

 # Runs retrieve -> draft -> critique -> (maybe revise loop) -> PAUSES before human_review
    app.invoke(initial_state, config= thread_config)

    """
    # using interrupt before human review paused the state to that stage 
    # Graph is now paused. Pull out the current draft to show the human.
    CODE-
    paused_state = app.get_state(thread_config).values
    print("\n=== DRAFT ANSWER — AWAITING YOUR APPROVAL ===")
    print(paused_state["draft_answer"])

    decision = input(
        "\nPress Enter to APPROVE as-is, or type a corrected answer to OVERRIDE it: "
    ).strip()

    if decision:
        # Human is overriding — inject their edited answer back into the state
        app.update_state(thread_config, {"draft_answer": decision})

    # Resume execution from exactly where it paused (human_review -> finalize -> END)
    result = app.invoke(None, config=thread_config)

    """

# Check if we're actually paused, or if it went straight to finalize
    state_snapshot = app.get_state(thread_config)

    if state_snapshot.next:  # non-empty means graph is paused, waiting on a node
        print("\n=== AI-GENERATED ANALYSIS — AWAITING REVIEWER SIGN-OFF ===")
        print(state_snapshot.values["draft_answer"])

        decision = input("\nReviewer: press Enter to approve this AI-generated analysis, or enter your corrected assessment: ").strip()
        if decision:
            app.update_state(thread_config, {"draft_answer": decision})

        result = app.invoke(None, config=thread_config)
    else:
    # Graph already finished — no human review was required
        result = state_snapshot.values
        print("\n(No human review required — auto-finalized: factual extraction, high confidence)")

    print("\n=== FINAL ANSWER ===")
    print(result["final_answer"])


    print("\n=== FINAL ANSWER ===")
    print(result["final_answer"])
    print(f"\n(Answered using document_id: {result['document_id']})")

    print("\n=== FULL REASONING TRACE (messages) ===")
    for msg in result["messages"]:
        role = msg.__class__.__name__.replace("Message", "")
        print(f"[{role}] {msg.content}\n")


