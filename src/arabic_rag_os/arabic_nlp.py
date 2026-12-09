"""Arabic & Bilingual Enterprise NLP Pipeline.

Provides deterministic, zero-dependency Arabic normalization, diacritics/tatweel
stripping, Arabic-Indic numeral folding, bilingual AR+EN tokenization, stopword
filtering, light morphological stemming, and character n-gram extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Arabic diacritics (Harakaat / Tashkeel / Quranic annotation marks)
_ARABIC_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)
_TATWEEL_RE = re.compile(r"\u0640+")
_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")

# Arabic-Indic (Eastern) and Extended Arabic-Indic (Persian) digits -> ASCII
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

# Alef, Yaa/Alef Maqsura, Taa Marbuta, Hamza-on-carrier normalizations
_ARABIC_CHAR_TRANSLATION = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
        "گ": "ك",
        "پ": "ب",
        "چ": "ج",
        "ڤ": "ف",
    }
)

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_TOKEN_RE = re.compile(r"[\u0621-\u064A]+|[A-Za-z][A-Za-z0-9_\-\.]*[A-Za-z0-9]|[A-Za-z]|[0-9]+(?:\.[0-9]+)?")
_WHITESPACE_RE = re.compile(r"\s+")

# Curated normalized Arabic stopwords (already normalized: alef->ا, yaa->ي, taa marbuta->ه)
ARABIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "في", "من", "علي", "الي", "عن", "مع", "ان", "انها", "انه", "انهم", "كان", "كانت", "يكون",
        "تكون", "هذا", "هذه", "هؤلاء", "ذلك", "تلك", "التي", "الذي", "الذين", "اللاتي", "اللواتي",
        "ما", "ماذا", "من", "متي", "اين", "كيف", "لماذا", "هل", "او", "ام", "ثم", "بل", "لكن",
        "ولكن", "كما", "حتي", "قد", "لقد", "لم", "لن", "لا", "ليس", "ليست", "غير", "دون", "بدون",
        "بعد", "قبل", "عند", "عندما", "حيث", "بين", "خلال", "ضد", "نحو", "حول", "فوق", "تحت",
        "امام", "خلف", "داخل", "خارج", "كل", "بعض", "جميع", "اي", "ايه", "ايضا", "فقط", "جدا",
        "كذلك", "هنا", "هناك", "هنالك", "الان", "اليوم", "وهو", "وهي", "وهم", "هو", "هي", "هم",
        "هن", "انت", "انتي", "انتم", "انا", "نحن", "له", "لها", "لهم", "لنا", "لك", "لكم", "به",
        "بها", "بهم", "فيه", "فيها", "فيهم", "منه", "منها", "منهم", "عليه", "عليها", "عليهم",
        "اليه", "اليها", "اليهم", "عنه", "عنها", "عنهم", "معه", "معها", "معهم", "اذا", "اذ",
        "لو", "لولا", "كي", "لكي", "حيثما", "مهما", "اينما", "عبر", "وفقا", "طبقا", "بشان",
        "يتم", "تم", "تتم", "يمكن", "يجب", "ينبغي", "سوف", "عنده", "لدي", "لديه", "لديها",
    }
)

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could", "did",
        "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "more", "most", "must",
        "my", "no", "not", "of", "on", "or", "our", "out", "over", "shall", "she", "should",
        "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "those", "to", "under", "up", "us", "was", "we", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
    }
)

# Ordered longest-first Arabic inflectional prefixes & suffixes (normalized form)
_AR_PREFIXES: tuple[str, ...] = (
    "وبال", "فبال", "ولل", "فلل", "وال", "بال", "كال", "فال", "لل", "ال",
)
_AR_SINGLE_PREFIXES: tuple[str, ...] = ("و", "ف", "ب", "ك", "ل")
_AR_SUFFIXES: tuple[str, ...] = (
    "تما", "هما", "كما", "تان", "تين", "يون", "يين", "يات", "ات", "ون", "ين", "ان",
    "ها", "هم", "هن", "كم", "كن", "نا", "يه", "ه", "ي", "ت", "ك", "ا",
)

# Common enterprise Arabic synonym/variant expansions (normalized keys -> normalized expansions)
_ARABIC_DOMAIN_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "اجاز": ("عطله", "leave", "vacation"),
    "اجازه": ("عطله", "leave", "vacation"),
    "فاتور": ("zatca", "زكاه", "ضريب", "invoice"),
    "ضريب": ("vat", "zatca", "فاتور"),
    "راتب": ("مرتب", "اجر", "payroll", "salary"),
    "مرتب": ("راتب", "اجر", "payroll", "salary"),
    "جود": ("iso", "quality", "فحص", "عيب"),
    "امان": ("امن", "security", "حمايه"),
    "سري": ("خصوصي", "pii", "confidential"),
    "مورد": ("vendor", "supplier", "توريد"),
    "جمارك": ("customs", "شحن", "تخليص"),
}


@dataclass(frozen=True)
class ArabicNLPConfig:
    """Configuration flags for Arabic text normalization and indexing."""

    normalize_alef: bool = True
    normalize_yaa: bool = True
    normalize_taa_marbuta: bool = True
    normalize_digits: bool = True
    strip_diacritics: bool = True
    strip_tatweel: bool = True
    remove_stopwords: bool = True
    stem_tokens: bool = True
    min_token_length: int = 2


def strip_diacritics(text: str) -> str:
    """Remove Arabic Tashkeel/diacritics and Tatweel elongation characters."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = _TATWEEL_RE.sub("", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    return cleaned


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic and Persian digits to ASCII 0-9."""
    return text.translate(_DIGIT_TRANSLATION)


def normalize_arabic(text: str, config: ArabicNLPConfig | None = None) -> str:
    """Normalize Arabic and bilingual text for consistent search and matching."""
    cfg = config or ArabicNLPConfig()
    result = text
    if cfg.strip_diacritics:
        result = _ARABIC_DIACRITICS_RE.sub("", result)
    if cfg.strip_tatweel:
        result = _TATWEEL_RE.sub("", result)
    result = _ZERO_WIDTH_RE.sub("", result)
    if cfg.normalize_digits:
        result = normalize_digits(result)

    # Selective character folding if custom flags are passed
    if cfg.normalize_alef and cfg.normalize_yaa and cfg.normalize_taa_marbuta:
        result = result.translate(_ARABIC_CHAR_TRANSLATION)
    else:
        mapping: dict[str, str] = {"ؤ": "و", "ئ": "ي", "گ": "ك", "پ": "ب", "چ": "ج", "ڤ": "ف"}
        if cfg.normalize_alef:
            mapping.update({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
        if cfg.normalize_yaa:
            mapping["ى"] = "ي"
        if cfg.normalize_taa_marbuta:
            mapping["ة"] = "ه"
        result = result.translate(str.maketrans(mapping))

    # Normalize Arabic punctuation spacing
    result = result.replace("،", " ").replace("؛", " ").replace("؟", " ")
    result = _WHITESPACE_RE.sub(" ", result).strip()
    return result


def is_arabic_token(token: str) -> bool:
    """Return True if token contains Arabic letters."""
    return bool(_ARABIC_LETTER_RE.search(token))


def detect_language(text: str) -> str:
    """Detect dominant script of text: 'ar', 'en', or 'bilingual'."""
    ar_count = len(_ARABIC_LETTER_RE.findall(text))
    en_count = len(_LATIN_LETTER_RE.findall(text))
    total = ar_count + en_count
    if total == 0:
        return "en"
    ar_ratio = ar_count / total
    if ar_ratio >= 0.72:
        return "ar"
    if ar_ratio <= 0.20:
        return "en"
    return "bilingual"


def light_stem_arabic(token: str) -> str:
    """Apply conservative Light10-inspired Arabic light stemming.

    Input should ideally already be normalized via `normalize_arabic`.
    Preserves stems of length >= 3 to prevent over-stemming collisions.
    """
    word = normalize_arabic(token)
    if len(word) <= 3 or not is_arabic_token(word):
        return word

    # Step 1: Strip multi-char definite/prepositional prefixes
    for prefix in _AR_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix):]
            break
    else:
        # Strip single conjunction/preposition prefix only if word is long enough
        if len(word) >= 5 and word[0] in _AR_SINGLE_PREFIXES:
            # Avoid stripping leading 'و' from roots like 'وزارة' -> keep conservative
            candidate = word[1:]
            if len(candidate) >= 4:
                word = candidate

    # Step 2: Strip inflectional suffixes (up to 2 passes for compound suffixes like 'اتهم')
    for _ in range(2):
        stripped = False
        for suffix in _AR_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                stripped = True
                break
        if not stripped:
            break

    return word


def light_stem_english(token: str) -> str:
    """Apply lightweight deterministic English suffix normalization."""
    word = token.lower()
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("es") and len(word) > 4 and not word.endswith(("ses", "xes", "zes")):
        return word[:-1]
    if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str, config: ArabicNLPConfig | None = None) -> list[str]:
    """Tokenize bilingual Arabic + English text into normalized tokens."""
    cfg = config or ArabicNLPConfig()
    normalized = normalize_arabic(text, cfg)
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if len(low) < cfg.min_token_length and not low.isdigit():
            continue
        if cfg.remove_stopwords:
            if low in ARABIC_STOPWORDS or low in ENGLISH_STOPWORDS:
                continue
        tokens.append(low)
    return tokens


def tokenize_for_index(
    text: str,
    config: ArabicNLPConfig | None = None,
    include_surface_and_stem: bool = True,
) -> list[str]:
    """Produce index/query terms combining normalized surface tokens and light stems.

    Emitting both surface and stemmed forms gives exact-match boosts while still
    recalling morphologically inflected Arabic and English enterprise terms.
    """
    cfg = config or ArabicNLPConfig()
    base_tokens = tokenize(text, cfg)
    if not cfg.stem_tokens:
        return base_tokens

    terms: list[str] = []
    for tok in base_tokens:
        if is_arabic_token(tok):
            stem = light_stem_arabic(tok)
            if include_surface_and_stem:
                terms.append(tok)
                if stem != tok:
                    terms.append(stem)
            else:
                terms.append(stem)
        else:
            stem = light_stem_english(tok)
            if include_surface_and_stem:
                terms.append(tok)
                if stem != tok:
                    terms.append(stem)
            else:
                terms.append(stem)
    return terms


def expand_query_terms(tokens: list[str]) -> list[str]:
    """Expand normalized query tokens with curated bilingual MENA enterprise synonyms."""
    expanded = list(tokens)
    seen = set(tokens)
    for tok in tokens:
        stem = light_stem_arabic(tok) if is_arabic_token(tok) else light_stem_english(tok)
        for key in (tok, stem):
            if key in _ARABIC_DOMAIN_EXPANSIONS:
                for syn in _ARABIC_DOMAIN_EXPANSIONS[key]:
                    norm_syn = normalize_arabic(syn).lower()
                    if norm_syn not in seen:
                        expanded.append(norm_syn)
                        seen.add(norm_syn)
    return expanded


def extract_char_ngrams(text: str, min_n: int = 3, max_n: int = 4) -> list[str]:
    """Extract word-bounded character n-grams for Arabic morphological & typo resilience."""
    tokens = tokenize(text)
    grams: list[str] = []
    for tok in tokens:
        if len(tok) < min_n:
            grams.append(f"#{tok}#")
            continue
        padded = f"<{tok}>"
        for n in range(min_n, max_n + 1):
            if len(padded) < n:
                continue
            for idx in range(len(padded) - n + 1):
                grams.append(padded[idx : idx + n])
    return grams


def split_sentences(text: str) -> list[str]:
    """Split bilingual Arabic + English text into clean sentences/bullet units."""
    # Split on Arabic/Latin sentence terminators or newlines while keeping structured lines intact
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences: list[str] = []
    splitter = re.compile(r"(?<=[\.\!\?\u061F\u061B])\s+")
    for line in raw_lines:
        # Skip pure markdown horizontal rules or table separator rows
        if re.fullmatch(r"[\-\|\:\s\=]+", line):
            continue
        parts = splitter.split(line)
        for part in parts:
            cleaned = part.strip(" \t-*•")
            if len(cleaned) >= 12:
                sentences.append(cleaned)
    return sentences
