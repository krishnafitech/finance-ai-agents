"""Optional LLM step shared by all agents.

The agents compute every number with plain Python. The LLM is only used to
rewrite already-computed facts into readable text. If no API key is set, the
agents fall back to template text, so everything runs offline.

Set ANTHROPIC_API_KEY to turn the LLM step on. Optional: FINANCE_AGENT_MODEL.
"""
import os
import re

DEFAULT_MODEL = os.environ.get("FINANCE_AGENT_MODEL", "claude-sonnet-5-5")


def llm_available():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def rewrite(facts_text, instruction, max_tokens=800):
    """Return LLM text, or None if the LLM step is off or fails."""
    if not llm_available():
        return None
    import anthropic
    client = anthropic.Anthropic()
    prompt = (
        f"{instruction}\n\n"
        "Rules: use only the facts below. Do not add numbers, causes or names "
        "that are not in the facts. Keep every number exactly as written.\n\n"
        f"FACTS:\n{facts_text}"
    )
    try:
        msg = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except Exception as exc:  # network, auth, model name
        print(f"LLM step skipped: {exc}")
        return None


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers_match(source_text, generated_text):
    """Guardrail: every number in the generated text must appear in the facts.

    Returns (ok, unknown_numbers).
    """
    def clean(n):
        return n.replace(",", "").lstrip("-").rstrip(".")
    allowed = {clean(n) for n in NUM.findall(source_text)}
    found = {clean(n) for n in NUM.findall(generated_text)}
    unknown = sorted(n for n in found if n not in allowed and n not in {"", "0"})
    return (len(unknown) == 0, unknown)
