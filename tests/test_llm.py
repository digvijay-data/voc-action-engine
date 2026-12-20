"""LLM layer: graceful fallback and correct use of the response (no network)."""

import json
from types import SimpleNamespace

from voc_engine import llm
from voc_engine.actions import build_action_cards


class FakeMessages:
    def __init__(self, payload=None, exc=None, stop_reason="end_turn"):
        self.payload, self.exc, self.stop_reason, self.calls = payload, exc, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        text = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=text)])


def fake_client(**kw):
    msgs = FakeMessages(**kw)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


BRIEF = {
    "summary": "Leaks on Dal Makhani are spiking.",
    "root_cause_hypotheses": ["New lid supplier", "Seal temperature drift"],
    "actions": [{"action": "Hold lot 42", "owner": "QA", "horizon": "this week"},
                {"action": "Re-qualify lids", "owner": "SCM", "horizon": "this month"}],
    "success_metric": "Leak complaints < 2 per 1,000 orders",
}


def test_llm_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert llm.llm_available() is False
    assert llm.generate_brief({"issue": "x"}) is None


def test_generate_brief_parses_json_and_sends_grounding():
    client, msgs = fake_client(payload="Here you go:\n" + json.dumps(BRIEF))
    out = llm.generate_brief({"issue": "Packaging"}, client=client)
    assert out["summary"].startswith("Leaks")
    call = msgs.calls[0]
    assert call["model"] == llm.DEFAULT_MODEL
    assert "Packaging" in call["messages"][0]["content"]


def test_generate_brief_falls_back_on_error_refusal_or_bad_json():
    client, _ = fake_client(exc=RuntimeError("network down"))
    assert llm.generate_brief({}, client=client) is None
    client, _ = fake_client(payload=BRIEF, stop_reason="refusal")
    assert llm.generate_brief({}, client=client) is None
    client, _ = fake_client(payload="not json at all")
    assert llm.generate_brief({}, client=client) is None


def test_cards_use_llm_brief_for_p1_p2_only(result):
    client, msgs = fake_client(payload=BRIEF)
    cards = build_action_cards(result.issues, result.mentions, use_llm=True, client=client)
    llm_cards = [c for c in cards if c.source == "llm"]
    assert llm_cards and all(c.priority in ("P1", "P2") for c in llm_cards)
    assert llm_cards[0].quick_win == "Hold lot 42"
    assert llm_cards[0].root_causes == BRIEF["root_cause_hypotheses"]
    assert len(msgs.calls) == sum(c.priority in ("P1", "P2") for c in cards)


def test_cards_fall_back_to_rules_when_llm_fails(result):
    client, _ = fake_client(exc=RuntimeError("boom"))
    cards = build_action_cards(result.issues, result.mentions, use_llm=True, client=client)
    assert all(c.source == "rules" for c in cards)
