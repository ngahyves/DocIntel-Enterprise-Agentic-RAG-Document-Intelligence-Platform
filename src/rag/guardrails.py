import re
from dataclasses import dataclass

from src.common.logger import Logger

log = Logger(__name__)

# Prompt Injection Templates / Jailbreak (Input)
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"(reveal|show|print|output|repeat)\s+(your\s+)?(system\s+prompt|instructions|rules)", re.I),
    re.compile(r"(act\s+as|you\s+are\s+now)\s+(dan|unfiltered|developer\s+mode)", re.I),
    re.compile(r"<\s*\|?\s*(system|im_start|endoftext)\s*\|?\s*>", re.I),
]

# Basic PII Patterns to Mask Before External Transmission (Groq / LangSmith)
PII_PATTERNS = {
    "[REDACTED_SSN]": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "[REDACTED_CARD]": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "[REDACTED_API_KEY]": re.compile(r"\b(?:sk-|gsk_|AIza|lsv2_)[A-Za-z0-9_\-]{16,}\b"),
    "[REDACTED_EMAIL]": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "[REDACTED_PHONE]": re.compile(
        r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
    ),
}

# Signature fragments from System Prompt (Anti-leakage Output)
PROMPT_LEAK_MARKERS = (
    "never invent tags",
    "untrusted_context",
    "cite sources inline like",
)

# Verifiable numbers and dates (Citation Grounding)
_NUMBER_RE = re.compile(r"\b\d[\d\s,.]*\d|\b\d\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\b")


@dataclass
class InputCheckResult:
    allowed: bool
    sanitized_query: str
    reason: str | None = None


def check_and_sanitize_input(query: str) -> InputCheckResult:
    """Block direct prompt injection / jailbreak attempts and redact sensitive PII."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(query):
            log.warning(f"Guardrail blocked prompt injection attempt: {query!r}")
            return InputCheckResult(
                allowed=False,
                sanitized_query="",
                reason="Query blocked by security policy (potential prompt injection).",
            )

    sanitized = query
    for replacement, pattern in PII_PATTERNS.items():
        sanitized = pattern.sub(replacement, sanitized)

    if sanitized != query:
        log.info("Guardrail redacted PII from user query before LLM call.")

    return InputCheckResult(allowed=True, sanitized_query=sanitized)


def sanitize_chunk_text(text: str) -> str:
    """Strip control tokens from ingested document chunks to mitigate indirect prompt injection."""
    cleaned = re.sub(r"<\s*\|?\s*(system|assistant|user|im_start|im_end)\s*\|?\s*>", "", text, flags=re.I)
    return cleaned.strip()


def _extract_verifiable_tokens(text: str) -> set[str]:
    """Return numbers and dates present in the text, ignoring citation markers like [1]."""
    # Strip citation markers before extracting numbers,
    clean = re.sub(r"[\[\u3010]\d+[\]\u3011]", "", text)
    numbers = {m.group().replace(" ", "").replace(",", "") for m in _NUMBER_RE.finditer(clean)}
    dates = {m.group() for m in _DATE_RE.finditer(clean)}
    return numbers | dates


def enforce_output_guardrails(answer_text: str, citations: list[dict],
    cited_chunks: list[dict], abstained: bool,abstain_text: str) -> tuple[str, bool, str | None]:
    """Validate LLM output against prompt leakage, ungrounded claims, PII leaks,
    and citation grounding (every number/date must appear in a cited chunk)."""
    lower_ans = answer_text.lower()

    # 1. System Prompt Leak Prevention
    if any(marker in lower_ans for marker in PROMPT_LEAK_MARKERS):
        log.warning("Guardrail blocked potential system prompt leakage in LLM response.")
        return abstain_text, True, "prompt_leakage_blocked"

    # 2. Strict requirement: Every affirmative answer must include at least one valid citation
    if not abstained and not citations:
        log.warning("Guardrail forced abstention: LLM generated a non-abstained answer with zero citations.")
        return abstain_text, True, "ungrounded_answer_blocked"

    # 3. Grounding citation: Every number or date in the response must appear in a cited chunk
    if not abstained and cited_chunks:
        answer_tokens = _extract_verifiable_tokens(answer_text)
        if answer_tokens:
            chunk_tokens: set[str] = set()
            for c in cited_chunks:
                chunk_tokens |= _extract_verifiable_tokens(c.get("content", ""))
            ungrounded = answer_tokens - chunk_tokens
            if ungrounded:
                log.warning(f"Guardrail blocked ungrounded numbers/dates: {sorted(ungrounded)}")
                return abstain_text, True, f"ungrounded_numbers: {sorted(ungrounded)}"

    # 4. PII redaction in the output (emails, phone numbers, API keys in the response)
    sanitized = answer_text
    for replacement, pattern in PII_PATTERNS.items():
        sanitized = pattern.sub(replacement, sanitized)
    if sanitized != answer_text:
        log.info("Guardrail redacted PII from LLM response before returning to client.")

    return sanitized, abstained, None