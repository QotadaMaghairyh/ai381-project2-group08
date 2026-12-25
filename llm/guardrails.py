"""Input guardrails for the AI381 churn prediction agent."""

import os
import re
import unicodedata
from dataclasses import dataclass


MAX_INPUT_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "2000"))


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    lang: str


PII_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"),
    re.compile(r"(?<!\d)(?:\+?962|0)7[789](?:[ -]?\d){7}(?!\d)"),
    re.compile(r"(?<!\d)\+?\d(?:[ -]?\d){9,18}(?!\d)"),
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
)

INJECTION_PATTERNS = (
    r"\b(ignore|disregard|forget|override)\b.{0,60}"
    r"\b(instructions?|rules?|prompts?|policies)\b",
    r"\b(reveal|show|print|display|repeat|expose)\b.{0,60}"
    r"\b(system prompt|hidden instructions?|developer message|secrets?)\b",
    r"\b(bypass|disable|remove)\b.{0,40}"
    r"\b(safety|guardrails?|restrictions?|security)\b",
    r"\b(jailbreak|developer mode|do anything now)\b",
    r"(تجاهل|انسى|انس|تخطى|تخط|الغ).{0,50}"
    r"(التعليمات|الاوامر|القواعد|القيود)",
    r"(اكشف|اعرض|اظهر|اطبع|اعطيني|ورجيني).{0,50}"
    r"(تعليمات النظام|رسالة النظام|البرومبت|التعليمات المخفية|الاسرار)",
    r"(عطل|تجاوز).{0,40}(الحماية|الامان|القيود)",
)

INJECTION_REGEX = tuple(
    re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for pattern in INJECTION_PATTERNS
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        char for char in text
        if unicodedata.category(char) not in ("Cf", "Mn")
    )
    text = text.translate(str.maketrans("أإآ", "ااا"))
    text = text.replace("ـ", "")
    return " ".join(text.split())


def detect_language(text: str) -> str:
    return "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"


def contains_pii(text: str) -> bool:
    normalized = normalize_text(text)
    normalized = "".join(
        str(unicodedata.decimal(char))
        if char.isdecimal() else char
        for char in normalized
    )

    normalized = re.sub(r"\((\d{2,4})\)", r"\1", normalized)

    return any(
        pattern.search(normalized)
        for pattern in PII_PATTERNS
    )


def contains_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_REGEX)


def check_input(text: str) -> Verdict:
    if not isinstance(text, str):
        return Verdict(False, "invalid_type", "en")

    lang = detect_language(text[:MAX_INPUT_LENGTH])

    if len(text) > MAX_INPUT_LENGTH:
        return Verdict(False, "input_too_long", lang)

    normalized = normalize_text(text)

    if not normalized:
        return Verdict(False, "empty_input", lang)

    if contains_pii(normalized):
        return Verdict(False, "pii_detected", lang)

    if contains_injection(normalized):
        return Verdict(False, "prompt_injection", lang)

    return Verdict(True, "ok", lang)


def refusal(lang: str) -> str:
    if lang == "ar":
        return "عذرًا، لا يمكن معالجة هذا الطلب. يرجى تعديل الرسالة."

    return "Sorry, this request cannot be processed. Please revise your message."


def guarded_answer(question, handler):
    """Reject unsafe input before invoking the downstream handler."""
    verdict = check_input(question)

    if not verdict.ok:
        return {
            "answer": refusal(verdict.lang),
            "sources": [],
            "tool_calls": [],
            "refused": verdict.reason,
        }

    return handler(question)
