from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class PauseState(TypedDict, total=False):
    question: str
    answer: str


def test_interrupt_resumes_on_same_checkpoint_thread():
    def ask(state):
        answer = interrupt({"question": state["question"]})
        return {"answer": answer["answer"]}

    builder = StateGraph(PauseState)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    app = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "resume-test"}}

    app.invoke({"question": "Which city?", "answer": ""}, config=config)
    paused = app.get_state(config)
    assert paused.tasks[0].interrupts[0].value == {"question": "Which city?"}

    resumed = app.invoke(Command(resume={"answer": "Dublin"}), config=config)
    assert resumed["answer"] == "Dublin"