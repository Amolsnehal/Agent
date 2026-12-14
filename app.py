from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import graph, render_markdown
from scout.models import HiringRequest

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market briefs, with a human clarification step when needed.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "snapshot" not in st.session_state:
    st.session_state.snapshot = None

with st.form("hiring_request"):
    role = st.text_input("Role", placeholder="e.g. Senior Python Engineer")
    location = st.text_input("Location", placeholder="e.g. Austin, Texas")
    c1, c2, c3 = st.columns(3)
    seniority = c1.text_input("Seniority (optional)")
    work_mode = c2.selectbox("Work mode (optional)", ["", "Remote", "Hybrid", "On-site"])
    currency = c3.text_input("Preferred currency (optional)", placeholder="USD")
    details = st.text_area("Additional details (optional)", height=80)
    submitted = st.form_submit_button("Scout the market", type="primary")

config = {"configurable": {"thread_id": st.session_state.thread_id}}
if submitted:
    try:
        request = HiringRequest(
            role=role, location=location, seniority=seniority or None,
            work_mode=work_mode or None, currency=currency or None, details=details or None,
        )
        with st.spinner("Researching the talent market..."):
            graph.invoke({"request": request.model_dump()}, config=config)
        st.session_state.snapshot = graph.get_state(config)
    except Exception as exc:
        st.error(f"Scout run failed: {exc}")

snapshot = st.session_state.snapshot
if snapshot and snapshot.tasks:
    pause = next(
        (interrupt.value for task in snapshot.tasks for interrupt in task.interrupts),
        {"questions": []},
    )
    questions = pause.get("questions", [])
    st.subheader("A little more context")
    st.caption("Your run is paused here and will resume on the same thread.")
    with st.form("clarifications"):
        answers = {}
        for index, question in enumerate(questions):
            answers[question] = st.text_input(question, key=f"answer_{index}")
        resume = st.form_submit_button("Continue research", type="primary")
    if resume:
        try:
            with st.spinner("Resuming research..."):
                graph.invoke(Command(resume={"answers": answers}), config=config)
            st.session_state.snapshot = graph.get_state(config)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not resume the scout run: {exc}")
elif snapshot and snapshot.values.get("brief"):
    brief_data = snapshot.values["brief"]
    st.markdown(render_markdown(brief_data))
    with st.expander("Structured JSON"):
        st.json(brief_data)
    with st.expander("Search plan and evidence"):
        st.json({
            "plan": snapshot.values.get("plan"),
            "unique_postings": len(snapshot.values.get("postings", [])),
            "postings": snapshot.values.get("postings", []),
        })

with st.sidebar:
    st.markdown("### About")
    st.write("The app searches the public Arbeitnow jobs API. An OpenAI-compatible model is used for clarification, planning, tool selection, and structured analysis.")
    st.caption("A new run uses a fresh in-memory thread. Paused runs are resumable while this app process is running.")