"""Optional LLM layer (Anthropic Claude).

The engine never *needs* an LLM: every output has a deterministic,
rule-based version. When ``ANTHROPIC_API_KEY`` is set (and the ``anthropic``
package is installed) the action briefs are rewritten by Claude using the
computed stats and real customer quotes as grounding. Any error — missing
key, network failure, refusal, rate limit — falls back silently to the
template output, so the dashboard and CLI always work.
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("VOC_LLM_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """You are a customer-experience analyst for a D2C packaged-food brand.
You turn Voice-of-Customer statistics and real customer quotes into a concise action brief
for the owning team. Be specific to the evidence: name the product/region/channel hotspot,
quote numbers given to you, and never invent numbers or facts that are not in the input.
Respond with JSON only, matching this shape:
{"summary": str (1-2 sentences, what is happening and why it matters),
 "root_cause_hypotheses": [str, ...] (2-3 items),
 "actions": [{"action": str, "owner": str, "horizon": "this week" | "this month" | "this quarter"}] (3 items),
 "success_metric": str}"""


def llm_available() -> bool:
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _extract_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def generate_brief(issue: dict, client=None, model: str = DEFAULT_MODEL) -> dict | None:
    """Ask Claude for an action brief. Returns ``None`` on any failure."""
    if client is None:
        if not llm_available():
            return None
        import anthropic

        client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": json.dumps(issue, default=str, indent=2)}],
        )
    except Exception as exc:  # network, auth, rate limit, bad request ...
        logger.warning("LLM call failed, using template brief: %s", exc)
        return None
    if getattr(response, "stop_reason", None) == "refusal":
        return None
    text = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", "") == "text")
    brief = _extract_json(text)
    if not brief or "actions" not in brief:
        return None
    return brief
