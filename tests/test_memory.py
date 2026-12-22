"""Tests for persistent conversation memory, isolation, and LangGraph SqliteSaver."""

from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agents.supervisor import SalesSupervisorGraph
from app.memory.checkpointer import get_sqlite_checkpointer
from app.memory.conversation_store import ConversationStore


class ContextCheckLLM:
    """Verifies whether previous messages were passed in follow-up context."""

    def invoke(self, messages):
        sys_msg = messages[0].content.lower()
        human_msg = messages[-1].content
        if "resolving follow-up" in sys_msg:
            assert "DesiBook Pro Laptop" in human_msg
            return AIMessage(content="Which of DesiBook Pro Laptop products has highest return rate?")
        if "langgraph supervisor" in sys_msg:
            return AIMessage(content='{"route": "data_analyst", "reason": "Follow-up query"}')
        if "sqlite sql generator" in sys_msg:
            return AIMessage(content="SELECT product_name FROM products LIMIT 2")
        if "executive, management-ready" in sys_msg:
            return AIMessage(content=f"REVISED REPORT BASED ON: {human_msg[:400]}")
        return AIMessage(content="Follow-up answered accurately.")


def test_conversation_store_isolation_and_deletion():
    store = ConversationStore()
    c1 = store.create_conversation(title="Thread Alpha")
    c2 = store.create_conversation(title="Thread Beta")

    store.add_message(c1.conversation_id, "user", "Secret alpha question")
    store.add_message(c2.conversation_id, "user", "Beta question")

    d1 = store.get_conversation_detail(c1.conversation_id)
    d2 = store.get_conversation_detail(c2.conversation_id)

    assert len(d1["messages"]) == 1
    assert d1["messages"][0]["content"] == "Secret alpha question"
    assert len(d2["messages"]) == 1
    assert d2["messages"][0]["content"] == "Beta question"

    assert store.delete_conversation(c1.conversation_id) is True
    assert store.delete_conversation(c2.conversation_id) is True
    assert store.get_conversation_detail(c1.conversation_id) is None


def test_langgraph_sqlite_checkpoint_persists_across_turns(tmp_path: Path):
    db_file = tmp_path / "lg_checkpoints.db"
    cp = get_sqlite_checkpointer(db_path=db_file)
    graph = SalesSupervisorGraph(checkpointer=cp)

    config = {"configurable": {"thread_id": "thread-persist-1"}}
    # Seed turn 1 state into persistent checkpointer
    graph.graph.update_state(
        config,
        {
            "messages": [
                {"role": "user", "content": "Show top 5 products in North"},
                {"role": "assistant", "content": "1. DesiBook Pro Laptop Pro ..."},
            ],
            "report_draft": "# Initial Draft\nRevenue: ₹15.10 Cr",
        },
    )

    with (
        patch("app.agents.supervisor.get_llm", return_value=ContextCheckLLM()),
        patch("app.agents.data_analyst.get_llm", return_value=ContextCheckLLM()),
        patch("app.agents.report_writer.get_llm", return_value=ContextCheckLLM()),
    ):
        # Turn 2: follow-up data question uses persisted assistant message
        res1 = graph.invoke_query(
            question="Which of those has the highest return rate?",
            conversation_id="thread-persist-1",
            request_id="req-mem-1",
        )
        assert "DesiBook Pro Laptop" in res1["standalone_question"]

        # Turn 3: follow-up report edit reuses report_draft from checkpoint
        res2 = graph.invoke_query(
            question="Add a section about regional performance.",
            conversation_id="thread-persist-1",
            request_id="req-mem-2",
        )
        assert res2["route"] == "report_revision"
        assert "Initial Draft" in res2["final_answer"]
