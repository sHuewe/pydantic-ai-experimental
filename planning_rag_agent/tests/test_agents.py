import asyncio

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agents import PlanningRagAgent, PhaseState, TurnState
from config import AgentConfig
from vector_store import Chunk


class FakeStore:
    def __init__(self):
        self.queries = []

    async def search(self, query):
        self.queries.append(query)
        key = query.lower()
        if "narrow" in key:
            return [Chunk(id="rotation", content="Original rotation text", metadata={}, distance=0.1)]
        if "backup" in key:
            return [Chunk(id="backup", content="Original backup text", metadata={}, distance=0.1)]
        return [
            Chunk(id="auth", content="Original auth text", metadata={}, distance=0.1),
            Chunk(id="noise", content="Irrelevant text", metadata={}, distance=0.2),
        ]


def reply(info, **args):
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def call(name, **args):
    return ModelResponse(parts=[ToolCallPart(name, args)])


def return_values(messages):
    return [p.content for message in messages for p in message.parts if isinstance(p, ToolReturnPart)]


def test_planning_main_and_reentry_use_verified_chunks():
    store = FakeStore()
    planner_calls, main_calls, knowledge_calls = [], [], []

    def planner(messages, info):
        planner_calls.append(messages)
        names = {t.name for t in info.function_tools}
        if len(planner_calls) == 1:
            assert names == {"request_additional_knowledge", "write_plan"}
            return call("request_additional_knowledge", question="auth setup")
        # One of two knowledge calls reserved for main. Native plan writer is available.
        assert names == {"write_plan"}
        assert "Original rotation text" in str(return_values(messages))
        assert "Irrelevant text" not in str(return_values(messages))
        if len(planner_calls) == 2:
            return call("write_plan", items=[
                {"id": "setup", "content": "Explain setup", "status": "pending"},
                {"id": "backup", "content": "Explain backup", "status": "pending"},
            ])
        return ModelResponse(parts=[TextPart("Preparation complete")])

    def knowledge(messages, info):
        knowledge_calls.append(messages)
        assert set(t.name for t in info.function_tools) <= {"knowledge_search"}
        if len(knowledge_calls) == 1:
            return call("knowledge_search", query="narrow rotation")
        if len(knowledge_calls) == 2:
            return reply(info, selected_tokens=["K1", "K3"], coverage="partial", open_questions=["backup"])
        return reply(info, selected_tokens=["K1"], coverage="complete", open_questions=[])

    def main(messages, info):
        main_calls.append(messages)
        assert "Original auth text" in str(messages)
        assert "Original rotation text" in str(messages)
        assert "Irrelevant text" not in str(messages)
        assert "Explain setup" in str(messages)
        assert "Explain backup" in str(messages)
        names = {t.name for t in info.function_tools}
        assert {"write_plan", "read_plan", "add_task", "update_task_status",
                "update_task_statuses", "remove_task"} <= names
        if len(main_calls) == 1:
            assert "request_additional_knowledge" in names
            return call("request_additional_knowledge", question="backup policy")
        assert "request_additional_knowledge" not in names
        assert "Original backup text" in str(return_values(messages))
        if len(main_calls) == 2:
            return call("update_task_statuses", updates=[
                {"task_id": "setup", "status": "completed"},
                {"task_id": "backup", "status": "completed"},
            ])
        return ModelResponse(parts=[TextPart("Answer [auth] [rotation] [backup]")])

    agent = PlanningRagAgent(FunctionModel(main), store,
                             AgentConfig(max_additional_knowledge_calls=2, max_knowledge_searches=1),
                             planning_model=FunctionModel(planner), knowledge_model=FunctionModel(knowledge))
    result = asyncio.run(agent.run_turn("How do I configure Northstar?"))
    assert result.answer == "Answer [auth] [rotation] [backup]"
    assert [item.content for item in result.initial_plan] == ["Explain setup", "Explain backup"]
    assert [item.status.value for item in result.initial_plan] == ["pending", "pending"]
    assert [item.id for item in result.plan] == ["setup", "backup"]
    assert [item.status.value for item in result.plan] == ["completed", "completed"]
    assert [t.phase for t in result.knowledge] == ["planning", "main"]
    assert [[c.id for c in t.result.chunks] for t in result.knowledge] == [["auth", "rotation"], ["backup"]]
    assert store.queries == ["auth setup", "narrow rotation", "backup policy"]
    assert [t.searches for t in result.knowledge] == [2, 1]


def test_fabricated_selection_is_retried_and_duplicates_do_not_consume_budget():
    store = FakeStore()
    calls = []

    def knowledge(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return reply(info, selected_tokens=["fabricated"], coverage="complete", open_questions=[])
        # Core v2 reports tool retries as ToolReturnPart(outcome="retried").
        assert any(isinstance(p, ToolReturnPart) and p.outcome == "retried"
                   and "Select only distinct tokens" in str(p.content)
                   for m in messages for p in m.parts)
        return reply(info, selected_tokens=["K1"], coverage="partial", open_questions=[])

    model = FunctionModel(knowledge)
    agent = PlanningRagAgent(model, store, AgentConfig(max_additional_knowledge_calls=2))
    turn = TurnState(2)

    async def scenario():
        first = await agent._request_knowledge(PhaseState(turn, "planning"), "Auth")
        duplicate = await agent._request_knowledge(PhaseState(turn, "main"), " AUTH ")
        assert first.status == "ok" and [c.id for c in first.chunks] == ["auth"]
        assert duplicate.status == "duplicate"
        assert turn.calls == 1
        assert turn.trace[0].result.chunks[0].content == "Original auth text"

    asyncio.run(scenario())
    assert store.queries == ["Auth"]
    assert len(calls) == 2


def test_simple_question_does_not_trigger_retrieval():
    store = FakeStore()
    planner = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("No plan needed")]))
    main = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("Hello")]))
    result = asyncio.run(PlanningRagAgent(main, store, AgentConfig(), planning_model=planner).run_turn("Hi"))
    assert result.answer == "Hello"
    assert result.plan is None
    assert not result.knowledge and not store.queries


def test_failed_retrieval_is_error_not_not_found():
    class BrokenStore:
        async def search(self, query):
            raise RuntimeError("unavailable")

    model = FunctionModel(lambda messages, info: reply(info, selected_tokens=[], coverage="unknown", open_questions=[]))
    agent = PlanningRagAgent(model, BrokenStore(), AgentConfig(), knowledge_required=False)
    result = asyncio.run(agent._request_knowledge(PhaseState(TurnState(5), "main"), "auth"))
    assert result.status == "error"
    assert not result.chunks


def test_planning_disabled_retrieves_initial_knowledge_without_using_reentry_budget():
    store = FakeStore()

    def disabled_planner(messages, info):
        raise AssertionError("Planning must not run when disabled")

    def knowledge(messages, info):
        return reply(info, selected_tokens=["K1"], coverage="complete", open_questions=[])

    main_calls = []

    def main(messages, info):
        main_calls.append(messages)
        assert "Original auth text" in str(messages)
        if len(main_calls) == 1:
            assert [t.name for t in info.function_tools] == ["request_additional_knowledge"]
            return call("request_additional_knowledge", question="backup policy")
        assert "Original backup text" in str(return_values(messages))
        assert not info.function_tools
        return ModelResponse(parts=[TextPart("Answer")])

    agent = PlanningRagAgent(FunctionModel(main), store,
                             AgentConfig(planning_enabled=False, max_additional_knowledge_calls=1),
                             planning_model=FunctionModel(disabled_planner),
                             knowledge_model=FunctionModel(knowledge))
    result = asyncio.run(agent.run_turn("How do I configure authentication?"))
    assert [t.phase for t in result.knowledge] == ["initial", "main"]
    assert store.queries == ["How do I configure authentication?", "backup policy"]
    assert result.plan is None


def test_planning_tool_limit_preserves_main_budget():
    store = FakeStore()

    def planner(messages, info):
        assert not info.function_tools
        return ModelResponse(parts=[TextPart("No plan needed")])

    def main(messages, info):
        assert "request_additional_knowledge" in {t.name for t in info.function_tools}
        return ModelResponse(parts=[TextPart("Answer")])

    agent = PlanningRagAgent(FunctionModel(main), store, AgentConfig(max_planning_tool_calls=0),
                             planning_model=FunctionModel(planner))
    asyncio.run(agent.run_turn("Question"))
    assert not store.queries


def test_zero_reentry_budget_disables_tools_but_not_initial_retrieval():
    store = FakeStore()

    def knowledge(messages, info):
        return reply(info, selected_tokens=["K1"], coverage="complete", open_questions=[])

    def main(messages, info):
        assert not info.function_tools
        return ModelResponse(parts=[TextPart("Answer")])

    agent = PlanningRagAgent(FunctionModel(main), store,
                             AgentConfig(planning_enabled=False, max_additional_knowledge_calls=0),
                             knowledge_model=FunctionModel(knowledge))
    result = asyncio.run(agent.run_turn("auth setup"))
    assert [t.phase for t in result.knowledge] == ["initial"]


def test_required_knowledge_failure_aborts():
    import pytest

    class BrokenStore:
        async def search(self, query):
            raise RuntimeError("unavailable")

    agent = PlanningRagAgent(FunctionModel(lambda *args: None), BrokenStore(), AgentConfig())
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(agent._request_knowledge(PhaseState(TurnState(5), "main"), "auth"))


def test_unavailable_optional_knowledge_disables_tools():
    def model(messages, info):
        assert not info.function_tools
        return ModelResponse(parts=[TextPart("Answer")])

    agent = PlanningRagAgent(FunctionModel(model), None, AgentConfig(planning_enabled=False),
                             knowledge_required=False)
    result = asyncio.run(agent.run_turn("Question"))
    assert result.knowledge == []


def test_native_plan_writes_count_toward_planning_tool_limit():
    store = FakeStore()
    planner_calls = []

    def planner(messages, info):
        planner_calls.append(messages)
        names = {t.name for t in info.function_tools}
        if len(planner_calls) == 1:
            assert names == {"write_plan", "request_additional_knowledge"}
            return call("write_plan", items=[{"id": "initial", "content": "Review setup"}])
        assert not names  # Writing the plan consumed the single planning tool call.
        return ModelResponse(parts=[TextPart("Ready")])

    def main(messages, info):
        assert "Review setup" in str(messages)
        assert "request_additional_knowledge" in {t.name for t in info.function_tools}
        return ModelResponse(parts=[TextPart("Answer")])

    result = asyncio.run(PlanningRagAgent(FunctionModel(main), store,
                         AgentConfig(max_planning_tool_calls=1, max_additional_knowledge_calls=2),
                         planning_model=FunctionModel(planner)).run_turn("Question"))
    assert [item.id for item in result.initial_plan] == ["initial"]
    assert not store.queries


def test_native_plan_isolation_between_turns():
    planner_calls = []

    def planner(messages, info):
        planner_calls.append(messages)
        if len(planner_calls) == 1:
            return call("write_plan", items=[{"id": "first", "content": "Unique first turn plan"}])
        return ModelResponse(parts=[TextPart("Ready")])

    main_calls = []

    def main(messages, info):
        main_calls.append(messages)
        if len(main_calls) == 1:
            assert "Unique first turn plan" in str(messages)
        else:
            assert "Unique first turn plan" not in str(messages)
        return ModelResponse(parts=[TextPart("Answer")])

    agent = PlanningRagAgent(FunctionModel(main), FakeStore(), AgentConfig(),
                             planning_model=FunctionModel(planner))

    async def scenario():
        first = await agent.run_turn("First task")
        second = await agent.run_turn("Second task")
        assert first.initial_plan[0].id == "first"
        assert second.initial_plan is None
        assert second.plan is None

    asyncio.run(scenario())


def test_planner_cannot_mark_steps_completed():
    calls = []

    def planner(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return call("write_plan", items=[{"id": "bad", "content": "Done prematurely", "status": "completed"}])
        assert "Plan not updated" in str(return_values(messages))
        return ModelResponse(parts=[TextPart("No plan")])

    main = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("Answer")]))
    result = asyncio.run(PlanningRagAgent(main, FakeStore(), AgentConfig(),
                         planning_model=FunctionModel(planner)).run_turn("Question"))
    assert result.initial_plan is None
    assert result.plan is None


def test_batched_native_plan_calls_cannot_exceed_budget():
    calls = []

    def planner(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return ModelResponse(parts=[
                ToolCallPart("write_plan", {"items": [{"id": "first", "content": "First plan"}]}),
                ToolCallPart("write_plan", {"items": [{"id": "second", "content": "Over budget plan"}]}),
            ])
        assert not info.function_tools
        assert "Planning tool budget exhausted" in str(return_values(messages))
        return ModelResponse(parts=[TextPart("Ready")])

    main = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("Answer")]))
    result = asyncio.run(PlanningRagAgent(main, FakeStore(), AgentConfig(max_planning_tool_calls=1),
                         planning_model=FunctionModel(planner)).run_turn("Question"))
    assert [item.id for item in result.initial_plan] == ["first"]
