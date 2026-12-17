import asyncio

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart, RetryPromptPart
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
        assert [t.name for t in info.function_tools] in (["request_additional_knowledge"], [])
        if len(planner_calls) == 1:
            return call("request_additional_knowledge", question="auth setup")
        assert not info.function_tools  # One of two calls reserved for main.
        assert "Original rotation text" in str(return_values(messages))
        assert "Irrelevant text" not in str(return_values(messages))
        return reply(info, plan={"goal": "Describe authentication", "steps": ["Explain setup", "Explain backup"]})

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
        if len(main_calls) == 1:
            assert [t.name for t in info.function_tools] == ["request_additional_knowledge"]
            return call("request_additional_knowledge", question="backup policy")
        assert not info.function_tools
        assert "Original backup text" in str(return_values(messages))
        return ModelResponse(parts=[TextPart("Answer [auth] [rotation] [backup]")])

    agent = PlanningRagAgent(FunctionModel(main), store,
                             AgentConfig(max_additional_knowledge_calls=2, max_knowledge_searches=1),
                             planning_model=FunctionModel(planner), knowledge_model=FunctionModel(knowledge))
    result = asyncio.run(agent.run_turn("How do I configure Northstar?"))
    assert result.answer == "Answer [auth] [rotation] [backup]"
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
        assert any(isinstance(p, RetryPromptPart) for m in messages for p in m.parts)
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
    planner = FunctionModel(lambda messages, info: reply(info, plan=None))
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
        return reply(info, plan=None)

    def main(messages, info):
        assert [t.name for t in info.function_tools] == ["request_additional_knowledge"]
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
