"""Local bilingual retrieval over explicitly listed documents."""

import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from llm.guardrails import (
    check_input,
    contains_injection,
    contains_pii,
    detect_language,
    normalize_text,
)

DOCS_DIR = Path(__file__).with_name("docs")
MAX_CHUNK_CHARS = 600
MAX_CONTEXT_CHARS = 1200
WORD_WEIGHT = 0.30
MIN_SCORE = 0.19
MIN_COVERAGE = 0.70
MIN_RELATIVE_SCORE = 0.70


class CorpusError(ValueError):
    """The corpus is not ready. Diagnostics never contain document text."""


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    language: str
    section: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk(DocumentChunk):
    score: float


@dataclass(frozen=True)
class RetrievalIndex:
    chunks: tuple[DocumentChunk, ...]
    words: TfidfVectorizer
    characters: TfidfVectorizer
    word_matrix: csr_matrix
    character_matrix: csr_matrix


def _read_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise CorpusError(f"Missing or unsafe file: {path.name}")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise CorpusError(f"Cannot read UTF-8 file: {path.name}") from None


def _split_paragraphs(text: str) -> Iterator[str]:
    """Keep contiguous excerpts, preferring paragraph and word boundaries."""
    for paragraph in re.split(r"\n\s*\n", text):
        remaining = paragraph.strip()
        while len(remaining) > MAX_CHUNK_CHARS:
            end = remaining.rfind(" ", 0, MAX_CHUNK_CHARS + 1)
            if end <= 0:
                end = MAX_CHUNK_CHARS
            yield remaining[:end]
            remaining = remaining[end:].lstrip()
        if remaining:
            yield remaining


def load_documents(
    docs_dir: Path = DOCS_DIR,
    approved_sources: Path | None = None,
) -> list[DocumentChunk]:
    """Load only listed local text files. Fail closed on any invalid source."""
    if docs_dir.is_symlink() or not docs_dir.is_dir():
        raise CorpusError("Missing or unsafe document directory")
    manifest = (
        approved_sources
        if approved_sources is not None
        else docs_dir / "approved_sources.json"
    )
    if manifest.parent.resolve() != docs_dir.resolve() or manifest.suffix != ".json":
        raise CorpusError("Expected a JSON source list in the document directory")
    try:
        names = json.loads(_read_file(manifest))
    except json.JSONDecodeError:
        raise CorpusError("Malformed source list JSON") from None
    if not isinstance(names, list) or not names:
        raise CorpusError("Expected a non-empty source list")
    if not all(
        isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*\.txt", n)
        for n in names
    ):
        raise CorpusError("Invalid source filename")
    if len(set(names)) != len(names):
        raise CorpusError("Duplicate source filename")

    chunks = []
    for name in sorted(names):
        text = _read_file(docs_dir / name)
        normalized = normalize_text(text)
        if not normalized:
            raise CorpusError(f"Empty document: {name}")
        # Check across paragraph boundaries as well as each resulting excerpt.
        if contains_pii(normalized) or contains_injection(normalized):
            raise CorpusError(f"Unsafe document: {name}")
        language = detect_language(text)
        for section, excerpt in enumerate(_split_paragraphs(text), 1):
            verdict = check_input(excerpt)
            if not verdict.ok:
                raise CorpusError(
                    f"Unsafe section: {name} #{section} ({verdict.reason})"
                )
            chunks.append(DocumentChunk(name, language, section, excerpt))
    return chunks


# Map domain terms in queries and documents alike, preserving the original evidence.
_ALIASES = {
    "churn": r"attrition|cancellations?|cancel(?:ling)?|unsubscribe|leaving|leave|ب?تسرب|ب?انسحاب|الغاء|مغادرة",
    "tenure": r"tenure_months|subscription (?:duration|length)|(?:مدة|فترة) اشتراك",
    "inputs": r"inputs?|fields?|features?|parameters?|information|details|data|بيانات|حقول|معلومات|مدخلات",
    "required": r"requires?|needed?|necessary|need|مطلوبة?|لازمة?|يتطلب|يحتاجها",
    "prediction": r"predict(?:ions?)?|estimate|تنبؤ|توقع|لتوقع|للتنبؤ|لتقدير",
    "limits": r"limit|maximum|minimum|range|negative|how many|حدود|حد|اقصى|ادنى",
    "decimals": r"fractional|decimal",
    "types": r"options|type",
    "values": r"valid|value",
    "send": r"provide|supply|submit",
    "returns": r"return|outputs?",
    "api": r"endpoint",
    "مقبولة": r"متاحة|مسموح بها",
    "تقبل": r"يقبل",
    "اتصالات": r"مكالمات",
    "خدمة": r"لخدمة|وخدمة",
    "probability": r"churn_probability|likelihood|score|chance|احتمال",
    "version": r"model_version|[بل]?اصدار|[بل]?نسخة",
    "charges": r"monthly_charges|fees?|رسوم|للرسوم|تكلفة",
    "support": r"support_calls|دعم",
    "contract": r"contracts?|عقد|عقود",
    "internet": r"internet_service|انترنت",
}
_PATTERNS = [
    (key, re.compile(rf"\b(?:{pattern})\b")) for key, pattern in _ALIASES.items()
]
_STOP = frozenset(
    "a an the is are was does do i we you it to from in for of about on with my what how which "
    "can could please me tell explain and or this that customer customers subscriber subscribers "
    "mean meaning why where should list make see interpret measure units get if by called "
    "identify used take possible describe there define definition give show model "
    "ما ماذا هل كيف من هو هي في على الى عن او و لي مع معنى يعني تعني اشرح عميل عملاء مشتركين نموذج لنموذج "
    "مقصود نفهم كم يمثل بالعربي وحدة قياس يمكن استخدام افسر تفسر اعرف اين اجد مستخدمة".split()
)

# The documents describe model inputs, not plan prices or account operations.
_OUT_OF_SCOPE = re.compile(
    r"\b(?:refunds?|discounts?|prices?|pricing|cancel(?:lation)? fees?|"
    r"cancel (?:my|our|the) |(?:fee|cost|charge) (?:of|for) |"
    r"استرداد|خصومات|اسعار|سعر|رسوم (?:ال)?الغاء|الغاء اشتراكي)\b"
)


def normalize_query(text: str) -> str:
    """Normalize digits, Arabic spelling and bilingual terminology for matching."""
    text = normalize_text(text).casefold()
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    text = re.sub(r"\bو?ال(?!غاء\b|تي\b|ذي\b)(?=[ء-ي]{2,}\b)", "", text)
    text = re.sub(r"\bو(?=[a-z])", "", text)
    for term, pattern in _PATTERNS:
        text = pattern.sub(term, text)
    return " ".join(
        token for token in re.findall(r"[a-z0-9_]+|[ء-ي]+", text) if token not in _STOP
    )


def build_index(chunks: list[DocumentChunk]) -> RetrievalIndex:
    """Fit sparse word and character features once, at application startup."""
    texts = [normalize_query(c.text) for c in chunks]
    if not texts or not all(texts):
        raise CorpusError("No searchable document content")
    words = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    characters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return RetrievalIndex(
        tuple(chunks),
        words,
        characters,
        words.fit_transform(texts),
        characters.fit_transform(texts),
    )


def retrieve(
    question: str,
    *,
    index: RetrievalIndex,
    lang: str | None = None,
    top_k: int = 2,
) -> list[RetrievedChunk]:
    """Rank evidence in the requested language, returning [] for insufficient matches."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    language = lang or ("ar" if re.search("[ء-ي]", question) else "en")
    if language not in {"ar", "en"}:
        raise ValueError("Expected ar or en")
    if _OUT_OF_SCOPE.search(normalize_text(question).casefold()):
        return []
    query = normalize_query(question)
    # TF-IDF silently drops unseen words. Reject queries dominated by them
    # so a shared word such as "probability" cannot carry an unrelated topic.
    terms = set(query.split())
    if not terms or sum(
        term in index.words.vocabulary_ for term in terms
    ) < MIN_COVERAGE * len(terms):
        return []
    words = cosine_similarity(index.words.transform([query]), index.word_matrix)[0]
    chars = cosine_similarity(
        index.characters.transform([query]), index.character_matrix
    )[0]
    scores = WORD_WEIGHT * words + (1 - WORD_WEIGHT) * chars
    ranked = [
        RetrievedChunk(c.source, c.language, c.section, c.text, float(score))
        for c, score in zip(index.chunks, scores)
        if score >= MIN_SCORE and c.language == language
    ]
    ranked.sort(key=lambda hit: (-hit.score, hit.source, hit.section))
    results = []
    remaining = MAX_CONTEXT_CHARS
    for hit in ranked[:top_k]:
        if (
            len(hit.text) > remaining
            or hit.score < MIN_RELATIVE_SCORE * ranked[0].score
        ):
            break
        results.append(hit)
        remaining -= len(hit.text) + 2  # Reserve a blank line between excerpts.
    return results
