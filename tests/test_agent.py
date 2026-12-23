from types import SimpleNamespace

import pytest

from agent import GroundingError, RAGAnswer, RAGCitationAgent
from vectorstore import Chunk, TfidfRetriever, simple_chunk_text


@pytest.mark.parametrize("value", ["true", "false", 0, 1])
def test_grounded_flag_requires_a_json_boolean(value):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RAGAnswer(**answer(grounded=value))


CHUNK = Chunk(id="pto", source="handbook", text="Employees receive 20 days of paid leave each year.")


def answer(**changes):
    data = dict(answer="Employees receive 20 days of paid leave.", grounded=True,
                self_reported_confidence=0.9,
                citations=[dict(chunk_id="pto", source="handbook", supporting_quote="20 days of paid leave")])
    data.update(changes)
    return data


class FakeClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        if output is None:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="Unstructured response")])
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="submit_rag_answer", input=output)])


def make_agent(outputs, **kwargs):
    retriever = TfidfRetriever()
    retriever.add_documents([CHUNK])
    client = FakeClient(outputs)
    return RAGCitationAgent(retriever=retriever, client=client, **kwargs), client


@pytest.mark.parametrize("citation", [
    dict(chunk_id="invented", source="handbook", supporting_quote="20 days"),
    dict(chunk_id="pto", source="invented", supporting_quote="20 days"),
    dict(chunk_id="pto", source="handbook", supporting_quote="90 days"),
    dict(chunk_id="pto", source="handbook", supporting_quote="   "),
    dict(chunk_id="pto", source="handbook", supporting_quote="0 days of paid"),
    dict(chunk_id="pto", source="handbook", supporting_quote="days of paid lea"),
    dict(chunk_id="pto", source="handbook", supporting_quote="."),
])
def test_rejects_invalid_evidence(citation):
    agent, _ = make_agent([])
    with pytest.raises(GroundingError):
        agent._check_grounding(RAGAnswer(**answer(citations=[citation])), {CHUNK.id: CHUNK})


def test_retry_uses_validation_feedback():
    agent, client = make_agent([answer(citations=[]), answer()])
    result = agent.query("paid leave")
    assert result.answer.grounded
    assert len(result.attempts) == 2
    assert "must include at least one citation" in client.calls[1]["messages"][0]["content"]


def test_missing_tool_call_is_retried_with_feedback():
    agent, client = make_agent([None, answer()])
    result = agent.query("paid leave")

    assert result.answer.grounded
    assert len(result.attempts) == 2
    assert "required answer tool call" in result.attempts[0].error
    assert "required answer tool call" in client.calls[1]["messages"][0]["content"]


def test_missing_tool_call_exhaustion_abstains():
    agent, client = make_agent([None, None], max_retries=1)
    result = agent.query("paid leave")

    assert not result.answer.grounded
    assert result.final_confidence <= 0.3
    assert len(result.attempts) == len(client.calls) == 2


def test_provider_error_is_not_retried():
    agent, client = make_agent([TimeoutError("provider unavailable")])

    with pytest.raises(TimeoutError, match="provider unavailable"):
        agent.query("paid leave")
    assert len(client.calls) == 1


def test_exhaustion_abstains():
    agent, client = make_agent([answer(citations=[])] * 2, max_retries=1)
    result = agent.query("paid leave")
    assert not result.answer.grounded
    assert result.final_confidence <= 0.3
    assert len(client.calls) == 2


def test_missing_context_skips_generation():
    agent, client = make_agent([])
    result = agent.query("spaceships")
    assert not result.answer.grounded
    assert result.is_low_confidence
    assert not client.calls


def test_fallback_runs_once_and_validates_new_sources():
    calls = []
    def search(query):
        calls.append(query)
        return [Chunk(id="space", source="search", text="Spaceships require fuel.")]
    data = answer(citations=[dict(chunk_id="space", source="search", supporting_quote="Spaceships require fuel.")])
    agent, client = make_agent([data], fallback_search_fn=search)
    result = agent.query("spaceships")
    assert result.used_fallback and result.answer.grounded
    assert len(calls) == len(client.calls) == 1


def test_fallback_failure_preserves_safe_low_confidence_result(caplog):
    def unavailable(_query):
        raise TimeoutError("search timed out")

    agent, client = make_agent([], fallback_search_fn=unavailable)
    result = agent.query("spaceships")

    assert not result.used_fallback
    assert result.is_low_confidence
    assert not result.answer.grounded
    assert not client.calls
    assert "Fallback search failed" in caplog.text


@pytest.mark.parametrize("duplicate", [
    CHUNK,
    Chunk(id="pto", source="untrusted", text="Employees receive 90 days of paid leave."),
])
def test_duplicate_only_fallback_preserves_original_answer(duplicate):
    agent, client = make_agent([answer()], low_confidence_threshold=1.0,
                               fallback_search_fn=lambda _: [duplicate])
    result = agent.query("paid leave")

    assert result.answer.grounded
    assert not result.used_fallback
    assert len(client.calls) == len(result.attempts) == 1
    assert [rc.chunk for rc in result.retrieved_chunks] == [CHUNK]


def test_fallback_keeps_unique_evidence_and_first_occurrence():
    fresh = Chunk(id="space", source="search", text="Spaceships require fuel.")
    conflicting = Chunk(id="space", source="other", text="Spaceships require no fuel.")
    data = answer(citations=[dict(chunk_id="space", source="search",
                                 supporting_quote="Spaceships require fuel.")])
    agent, client = make_agent([answer(), data], low_confidence_threshold=1.0,
                               fallback_search_fn=lambda _: [CHUNK, fresh, fresh, conflicting])
    result = agent.query("paid leave")

    assert result.used_fallback and result.answer.grounded
    assert len(client.calls) == 2
    assert [rc.chunk for rc in result.retrieved_chunks] == [CHUNK, fresh]


def test_fallback_abstention_cannot_replace_grounded_answer(caplog):
    fresh = Chunk(id="space", source="search", text="Spaceships require fuel.")
    invalid = answer(citations=[])
    agent, client = make_agent(
        [answer(), invalid, invalid],
        low_confidence_threshold=1.0,
        max_retries=1,
        fallback_search_fn=lambda _: [fresh],
    )

    result = agent.query("paid leave")

    assert result.used_fallback
    assert result.answer.grounded
    assert result.answer.answer == answer()["answer"]
    assert len(client.calls) == len(result.attempts) == 3
    assert [rc.chunk for rc in result.retrieved_chunks] == [CHUNK, fresh]
    assert "preserving initial answer" in caplog.text


@pytest.mark.parametrize("has_initial_context", [True, False])
def test_fallback_provider_timeout_preserves_initial_result(has_initial_context, caplog):
    import anthropic

    timeout = anthropic.APITimeoutError(request=SimpleNamespace(method="POST", url="https://example.com"))
    fresh = Chunk(id="space", source="search", text="Spaceships require fuel.")
    outputs = [answer(), timeout] if has_initial_context else [timeout]
    agent, client = make_agent(outputs, low_confidence_threshold=1.0,
                               fallback_search_fn=lambda _: [fresh])

    result = agent.query("paid leave" if has_initial_context else "spaceships")

    assert result.answer.grounded is has_initial_context
    assert not result.used_fallback
    assert result.is_low_confidence
    assert len(result.attempts) == int(has_initial_context)
    assert len(client.calls) == 1 + int(has_initial_context)
    assert [rc.chunk for rc in result.retrieved_chunks] == ([CHUNK] if has_initial_context else [])
    assert "Fallback answer generation failed" in caplog.text


def test_valid_quote_does_not_prove_answer_entailment():
    # Deliberate counterexample: this structural checker cannot catch a wrong
    # answer accompanied by a real, but contradictory, quotation.
    agent, _ = make_agent([])
    candidate = RAGAnswer(**answer(answer="Employees receive 90 days of paid leave."))
    agent._check_grounding(candidate, {CHUNK.id: CHUNK})


def test_whitespace_normalization():
    agent, _ = make_agent([])
    data = answer(citations=[dict(chunk_id="pto", source="handbook", supporting_quote="20  days\nof paid leave")])
    agent._check_grounding(RAGAnswer(**data), {CHUNK.id: CHUNK})


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"max_retries": -1}, {"low_confidence_threshold": float("nan")}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        make_agent([], **kwargs)


def test_retriever_rejects_duplicate_ids_without_changing_index():
    r = TfidfRetriever()
    r.add_documents([CHUNK])
    with pytest.raises(ValueError):
        r.add_documents([CHUNK])
    assert len(r.retrieve("leave")) == 1


def test_invalid_chunking_configuration():
    with pytest.raises(ValueError):
        simple_chunk_text("a long document", "test", chunk_size=5, overlap=5)


def test_fallback_cannot_replace_grounded_answer_with_lower_confidence():
    extra = Chunk(id="extra", source="search", text="Additional leave information.")
    agent, client = make_agent(
        [answer(), answer(answer="Weaker answer", self_reported_confidence=0.1)],
        low_confidence_threshold=1.0,
        fallback_search_fn=lambda _: [extra],
    )

    result = agent.query("paid leave")

    assert result.used_fallback
    assert len(client.calls) == 2
    assert result.answer.answer == answer()["answer"]
    assert result.final_confidence == agent._combine_confidence(
        result.retrieval_confidence, result.answer
    )


def test_wrong_tool_name_is_rejected_before_accepting_valid_payload():
    agent, client = make_agent([answer(), answer()])
    create = client.create

    def wrong_first_tool(**kwargs):
        response = create(**kwargs)
        if len(client.calls) == 1:
            response.content[0].name = "unrelated_tool"
        return response

    client.create = wrong_first_tool
    result = agent.query("paid leave")

    assert result.answer.grounded
    assert len(client.calls) == 2
    assert "required answer tool call" in result.attempts[0].error
    assert result.attempts[1].error is None
