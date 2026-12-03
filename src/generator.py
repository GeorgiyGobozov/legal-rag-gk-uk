import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import re
import time
import logging
from typing import List, Dict, Any, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from src.retriever import expand_legal_query
except Exception:  # pragma: no cover - защита от циклического импорта при нестандартном запуске
    def expand_legal_query(query: str) -> str:
        return query

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Служебные слова, которые не должны влиять на оценку смыслового покрытия.
STOPWORDS = {
    "это", "как", "что", "чем", "для", "или", "при", "без", "над", "под", "про",
    "если", "либо", "также", "так", "его", "ее", "её", "их", "они", "оно", "она",
    "он", "мы", "вы", "все", "весь", "вся", "всех", "быть", "был", "была", "было",
    "были", "есть", "нет", "может", "можно", "нужно", "должен", "должна", "должно",
    "который", "которая", "которое", "которые", "которых", "которым", "которой",
    "данный", "данная", "данное", "данные", "данных", "согласно", "статья", "статьи",
    "статье", "статью", "статьей", "часть", "части", "частью", "пункт", "пункта",
    "норма", "нормы", "норме", "норму", "право", "права", "прав", "правовой",
    "правового", "правовые", "правовых", "лицо", "лица", "лиц", "лицом", "гражданин",
    "гражданина", "граждан", "организация", "организации", "случай", "случае",
    "случаях", "вопрос", "вопросы", "ответ", "ответа", "предоставленных", "нормах",
    "фрагмент", "фрагмента", "фрагменты", "текст", "текста", "указан", "указана",
    "указано", "указаны", "предусмотрен", "предусмотрена", "предусмотрено",
}

SANCTION_MARKERS = {
    "штраф": "штраф",
    "лишение свободы": "лишен",
    "арест": "арест",
    "обязательные работы": "обязательн",
    "исправительные работы": "исправительн",
    "принудительные работы": "принудительн",
    "ограничение свободы": "ограничен",
}

FINITE_VERB_RE = re.compile(
    r"\b(?:является|являются|признается|признаются|наказывается|наказываются|"
    r"влечет|влекут|допущено|допущены|сопряжено|сопряжены|может|могут|"
    r"должен|должна|должно|должны|имеет|имеют|требует|требуют|наступает|"
    r"наступают|считается|считаются|относится|относятся|превышено|превышены|"
    r"необходимо|следует|разрешается|запрещается|освобождает|освобождаются|"
    r"несет|несут|было|были|есть)\b",
    re.IGNORECASE,
)

# Институты, которые легко «прилипают» из соседних статей УК РФ.
CROSS_NORM_MARKERS = (
    (r"крайн\w*\s+необходимост", "39", "крайняя необходимость (ст. 39 УК РФ)"),
    (r"задержани\w*\s+лица,?\s+совершивш\w*\s+преступлени", "38", "задержание лица, совершившего преступление (ст. 38 УК РФ)"),
)

REFUSAL_PATTERNS = [
    "в предоставленных нормах ответ",
    "ответ на данный вопрос отсутствует",
    "не регулируется предоставленными",
    "в контексте отсутствует",
]

CODE_RE = re.compile(r"\b(ГК|УК)\s*РФ\b", re.IGNORECASE)
CITATION_RE = re.compile(
    r"(?:ст\.?\s*|стать[а-яё]*\s*)(\d+(?:\.\d+)?)"
    r"(?:\s*,?\s*част[а-яё]*\s*(\d+))?",
    re.IGNORECASE,
)
NUMBER_CODE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(УК|ГК)\s*РФ\b", re.IGNORECASE)


# Служебные основы, которые не должны влиять на оценку смыслового покрытия.
STEM_STOPWORDS = {
    "граж", "закон", "росси", "кодек", "стать", "части", "норма", "право",
    "правов", "акт", "полож",
}


def _normalize_ws(text: str) -> str:
    """Схлопывает переводы строк и повторные пробелы, сохраняя смысл текста."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def _stem(word: str) -> str:
    """Очень лёгкий стеммер для сравнения русских словоформ без внешних зависимостей."""
    return word[:5]


def _content_stems(text: str) -> List[str]:
    words = re.findall(r"[а-яё]{4,}", (text or "").lower())
    stems = []
    for word in words:
        if word in STOPWORDS:
            continue
        stem = _stem(word)
        if stem in STEM_STOPWORDS:
            continue
        stems.append(stem)
    return stems


def _extract_citations(answer: str) -> List[Dict[str, Optional[str]]]:
    """
    Извлекает упоминания статей с кодексом и частью, если они указаны.
    Возвращает список словарей: {"code", "article", "part"}.
    """
    found: List[Dict[str, Optional[str]]] = []
    seen = set()

    def add(code: Optional[str], article: str, part: Optional[str]) -> None:
        key = (code, article, part)
        if key not in seen:
            seen.add(key)
            found.append({"code": code, "article": article, "part": part})

    for match in CITATION_RE.finditer(answer):
        article = match.group(1)
        part = match.group(2)
        window = answer[max(0, match.start() - 80): match.end() + 80]
        code_match = CODE_RE.search(window)
        code = f"{code_match.group(1).upper()} РФ" if code_match else None
        add(code, article, part)

    for match in NUMBER_CODE_RE.finditer(answer):
        add(f"{match.group(2).upper()} РФ", match.group(1), None)

    return found


def _is_structured_extractive(answer: str) -> bool:
    """Определяет наш детерминированный ответ, собранный непосредственно из текста нормы."""
    return bool(
        re.search(r"^\s*1\.\s*Применимая норма", answer, re.IGNORECASE)
        and "Содержание нормы (дословно)" in answer
    )


def _context_texts(context_chunks: List[Dict[str, Any]]) -> List[str]:
    return [str(c.get("text", "")) for c in context_chunks if c.get("text")]


def _is_context_echo(
    answer: str,
    context_chunks: List[Dict[str, Any]],
    citations: Optional[List[Dict[str, Optional[str]]]] = None,
) -> bool:
    """Ловит случаи, когда модель просто переписала фрагменты контекста."""
    answer_norm = _normalize_ws(answer).lower()
    if not answer_norm:
        return False

    citations = citations if citations is not None else _extract_citations(answer)
    if re.match(r"^\s*\[\d+\]", answer) and len(citations) >= 2:
        return True

    for text in _context_texts(context_chunks):
        norm = _normalize_ws(text).lower()
        if len(norm) < 80:
            continue
        # Достаточно совпадения заметного начала или конца нормы.
        if norm[:80] in answer_norm or norm[-80:] in answer_norm:
            return True

    return False


def _support_score(answer: str, context_chunks: List[Dict[str, Any]]) -> float:
    """Доля смысловых основ ответа, которые встречаются в тексте источников."""
    answer_stems = set(_content_stems(answer))
    if not answer_stems:
        return 0.0
    context_stems = set(_content_stems(" ".join(_context_texts(context_chunks))))
    if not context_stems:
        return 0.0
    return len(answer_stems & context_stems) / len(answer_stems)


def _unsupported_numbers(answer: str, context_chunks: List[Dict[str, Any]]) -> List[str]:
    """
    Ищет числа, которых нет в источнике. Служебные номера пунктов 1., 2., 3.
    и номера статей игнорируются. Проверяются прежде всего суммы, сроки и годы.
    """
    clean = re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer)
    clean = re.sub(
        r"(?:ГК|УК)\s*РФ.{0,40}?(?:ст\.?\s*|стать[а-яё]*\s*)\d+(?:\.\d+)?"
        r"(?:\s*,?\s*част[а-яё]*\s*\d+)?",
        "",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )

    answer_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", clean))
    context_numbers = set()
    for chunk in context_chunks:
        for field in ("text", "full_citation", "article_num", "part_num", "article_title"):
            context_numbers.update(
                re.findall(r"\d+(?:[.,]\d+)?", str(chunk.get(field, "")))
            )

    unsupported = []
    for number in answer_numbers:
        if number in context_numbers:
            continue
        digits = number.replace(",", "").replace(".", "")
        # Короткие числа 1-3 обычно являются нумерацией разделов, их не штрафуем.
        if len(digits) >= 3:
            unsupported.append(number)
    return sorted(unsupported)


def _unsupported_sanctions(answer: str, context_chunks: List[Dict[str, Any]]) -> List[str]:
    """Проверяет, не названа ли санкция, которой нет в тексте источника."""
    answer_lower = answer.lower()
    context_lower = " ".join(_context_texts(context_chunks)).lower()
    unsupported = []

    for label, stem in SANCTION_MARKERS.items():
        if re.search(rf"\b{re.escape(stem)}", answer_lower) and not re.search(
            rf"\b{re.escape(stem)}", context_lower
        ):
            unsupported.append(label)

    return unsupported


def _extract_sanction(text: str) -> Optional[str]:
    """Выделяет предложение с санкцией из текста нормы, если оно там есть."""
    match = re.search(r"(?:наказывается|наказываются|влечет|влекут)\b", text, re.IGNORECASE)
    if not match:
        return None

    start = match.start()
    sentence_end = len(text)
    for period in re.finditer(r"\.(?:\s|$)", text[start:]):
        sentence_end = start + period.end()
        break

    sanction = text[start:sentence_end].strip()
    return sanction or None


def _same_article_chunks(
    primary: Optional[Dict[str, Any]],
    context_chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Все найденные части той же статьи/кодекса, что и primary (без дублей)."""
    if not primary:
        return []
    code = str(primary.get("code", "")).strip()
    article = str(primary.get("article_num", "")).strip()
    out: List[Dict[str, Any]] = []
    seen = set()
    for chunk in context_chunks:
        if str(chunk.get("code", "")).strip() != code:
            continue
        if str(chunk.get("article_num", "")).strip() != article:
            continue
        key = (
            str(chunk.get("full_citation", "")),
            _normalize_ws(str(chunk.get("text", ""))),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(chunk)

    def part_key(chunk: Dict[str, Any]) -> Tuple[int, float]:
        part = str(chunk.get("part_num", "")).strip()
        try:
            return 0, float(part)
        except ValueError:
            return 1, 999.0

    out.sort(key=part_key)
    return out


def _short_citation(chunk: Dict[str, Any]) -> str:
    part = str(chunk.get("part_num", "")).strip()
    return f"ч. {part}" if part else ""


def _split_sentences(text: str) -> List[str]:
    cleaned = _normalize_ws(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[«\"А-ЯЁA-Z0-9])", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _clean_clause(text: str) -> str:
    return text.strip().strip(";,").rstrip(".").strip()


def _first_sentence(text: str, max_chars: int | None = None) -> str:
    """Первое содержательное предложение нормы (без технических хвостов).

    НЕ обрезаем по символам: «Итоговый ответ» не должен заканчиваться на полуслове.
    `max_chars` оставлен для совместимости, но по умолчанию не применяется.
    """
    cleaned = _normalize_ws(text or "").strip()
    if not cleaned:
        return ""
    for period in re.finditer(r"[.!?](?:\s|$)", cleaned):
        end = period.end()
        sent = cleaned[:end].strip()
        if len(sent) >= 12:
            return sent if max_chars is None else sent[:max_chars].strip()
    return cleaned if max_chars is None else cleaned[:max_chars].strip()


def _extract_conditions(text: str) -> list[str]:
    """Дословные фрагменты-условия из текста нормы (без добавления новых фактов)."""
    cleaned = _normalize_ws(text or "")
    parts = re.split(r"(?<=[.;])\s+", cleaned)
    out: list[str] = []
    keys = (
        r"\bесли\b", r"\bпри\b", r"\bв случае\b", r"\bкогда\b", r"\bв случаях\b",
        r"\bпри условии\b", r"\bнеобходимо\b", r"\bтолько\b",
    )
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if any(re.search(k, p, re.I) for k in keys):
            out.append(p)
    return out


def _build_conditions_answer(
    text: str,
    primary_part: str = "",
    related: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Собирает ответ на вопрос «при каких условиях...» из всех частей одной статьи.
    Формулировки остаются дословными; добавляются только связки «Условия:» и «—».
    """
    sentences = _split_sentences(text)
    if not sentences:
        return ""

    first = sentences[0]
    lower = first.lower()
    if "то есть" in lower:
        index = lower.index("то есть")
        lead = _clean_clause(first[:index].rstrip(",;:"))
        rest = first[index + len("то есть"):].strip()
    else:
        lead = _clean_clause(first)
        rest = ""

    clauses: List[Tuple[str, str]] = []
    if rest:
        parts = re.split(r",\s*(?=если\b)", rest, maxsplit=1, flags=re.I)
        for part in parts:
            cleaned = _clean_clause(part)
            if len(cleaned) >= 12:
                clauses.append((cleaned, f"ч. {primary_part}" if primary_part else ""))

    for sentence in sentences[1:]:
        cleaned = _clean_clause(sentence)
        if len(cleaned) >= 12:
            clauses.append((cleaned, ""))

    for chunk in related or []:
        citation = _short_citation(chunk)
        for sentence in _split_sentences(str(chunk.get("text", ""))):
            cleaned = _clean_clause(sentence)
            if len(cleaned) < 12:
                continue
            if any(cleaned == existing for existing, _ in clauses):
                continue
            clauses.append((cleaned, citation))

    if not clauses:
        return f"{lead}." if lead else ""

    lines = [f"{lead}."] if lead else []
    lines.append("Условия:")
    for clause, citation in clauses:
        suffix = f" ({citation})" if citation else ""
        lines.append(f"— {clause}{suffix};")
    return "\n".join(lines)


def _build_final_answer(
    query: str,
    citation: str,
    text: str,
    sanction: Optional[str],
    has_sanction: bool,
    code: str,
    related: Optional[List[Dict[str, Any]]] = None,
    sanction_citation: Optional[str] = None,
) -> str:
    """
    Краткий ИТОГОВЫЙ ответ, который отвечает именно на вопрос, но НЕ выходит за
    пределы дословного текста выбранной нормы (grounded; без LLM и без новых фактов).
    """
    q = query or ""
    base = _first_sentence(text)
    sanction_q = bool(re.search(r"ответствен|наказан|санкц|грозит|кара|накажут|чем\s+грозит", q, re.I))
    definition_q = bool(re.search(r"что\s+(?:призна|такое|понима|счита)|каков", q, re.I))
    yesno_q = bool(re.search(r"является\s+ли|считается\s+ли|можно\s+ли|допустимо\s+ли|правомерно", q, re.I))
    conditions_q = bool(re.search(r"при\s+каких\s+условиях|в\s+каких\s+случаях|когда|при\s+чем|при\s+каком", q, re.I))

    if conditions_q and not sanction_q:
        part_match = re.search(r"част[а-яё]*\s*(\d+)", citation, re.I)
        primary_part = part_match.group(1) if part_match else ""
        answer = _build_conditions_answer(text, primary_part, related)
        if answer:
            return answer

    if sanction_q:
        if has_sanction and sanction:
            return f"По норме {sanction_citation or citation}: {sanction}"
        for chunk in related or []:
            extra_sanction = _extract_sanction(str(chunk.get("text", "")))
            if extra_sanction:
                return f"По норме {chunk.get('full_citation', citation)}: {extra_sanction}"
        return (
            f"По тексту нормы {citation} отдельная санкция в выбранном фрагменте не указана; "
            f"см. дословное содержание выше."
        )

    if definition_q and base:
        return base

    if yesno_q and base:
        lower = base.lower()
        if lower.startswith("не является") or "не признается" in lower:
            return f"По тексту нормы — нет: {base}"
        if "является" in lower or "признается" in lower or "признаются" in lower:
            return f"По тексту нормы — да: {base}"
        return f"По тексту нормы: {base}"

    if base:
        return base
    return f"См. дословную норму {citation} выше."


class LegalGenerator:
    """
    Модуль генерации правовых ответов на базе Qwen2.5-0.5B-Instruct
    с контролем фактической точности (Faithfulness Guard).

    Основной ответ собирается экстрактивно из найденной нормы, а языковая
    модель добавляет только краткую квалификацию, если она подтверждается
    текстом источника.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch_dtype or (torch.float16 if self.device == "cuda" else torch.float32)

        # На CPU FP16 часто медленнее и может быть не поддержан; принудительно оставляем FP32.
        if self.device != "cuda" and self.dtype == torch.float16:
            self.dtype = torch.float32

        logger.info(f"Загрузка токенизатора {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        logger.info(f"Загрузка модели {self.model_name} на {self.device} ({self.dtype})...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.model.to(self.device)

        self.model.eval()
        logger.info("Модель Qwen2.5-0.5B-Instruct готова к инференсу.")

    @staticmethod
    def _format_context(context_chunks: List[Dict[str, Any]]) -> str:
        parts = []
        for index, chunk in enumerate(context_chunks, start=1):
            citation = chunk.get("full_citation", f"Источник {index}")
            title = chunk.get("article_title", "")
            title_part = f" ({title})" if title else ""
            text = _normalize_ws(chunk.get("text", ""))
            parts.append(f"[S{index}] {citation}{title_part}:\n{text}")
        return "\n\n".join(parts)

    def format_prompt(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        answer_mode: str = "hybrid",
    ) -> str:
        """
        Формирует промпт для ответа/квалификации. Никакой номер статьи
        заранее в ответ не подставляется: модель обязана опираться на [S1]...[Sn].
        """
        if answer_mode == "llm":
            task = (
                "Сформулируй краткий ответ на правовой вопрос (2–4 предложения) строго по этим "
                "фрагментам. Начни с прямого ответа, затем назови условие/санкцию, если они есть."
            )
        else:
            task = (
                "Сформулируй краткую правовую квалификацию (не более трёх предложений) "
                "строго по этим фрагментам."
            )

        system_instruction = (
            "Ты — русскоязычный юридический ассистент по ГК РФ и УК РФ.\n"
            f"Ниже даны фрагменты законодательства. {task}\n"
            "Если в вопросе спрашивают про условия, используй все части той же статьи "
            "(например, часть 1 и часть 2), а не только первый фрагмент.\n"
            "Не используй нумерованные списки: пиши связными законченными предложениями.\n"
            "ПРАВИЛА:\n"
            "1. Не пересказывай фрагменты и не перечисляй источники.\n"
            "2. Не добавляй статьи, санкции, суммы и сроки, которых нет в тексте.\n"
            "3. Не утверждай, что норма содержит санкцию, если в фрагменте её нет.\n"
            "4. Не подменяй необходимую оборону крайней необходимостью или задержанием лица.\n"
            "5. Если фрагменты не содержат ответа, напиши ровно: "
            "«В предоставленных нормах ответ отсутствует.»"
        )

        user_content = (
            f"ФРАГМЕНТЫ ЗАКОНОДАТЕЛЬСТВА:\n{self._format_context(context_chunks)}\n\n"
            f"ПРАВОВОЙ ВОПРОС:\n{query.strip()}\n\n"
            f"{'Ответ' if answer_mode == 'llm' else 'Квалификация'}:"
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    @staticmethod
    def select_primary_chunk(query: str, context_chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Выбирает основную норму для экстрактивного ответа.

        Приоритеты:
        1. Статья, явно указанная в вопросе (среди её частей выбирается лучшая).
        2. Совпадение смысловых основ с телом нормы, а не только с заголовком.
        3. Часть 1 и более ранние части при прочих равных.
        4. Фрагменты с редакционными сносками и «ссылками на другие статьи» штрафуются.
        """
        if not context_chunks:
            return None

        # Сленг и разговорные формулировки расширяем только для выбора нормы,
        # но явно указанную пользователем статью берём из исходного вопроса.
        selection_text = f"{query} {expand_legal_query(query)}"

        query_article = re.search(
            r"(?:ст\.?\s*|стать[а-яё]*\s*)(\d+(?:\.\d+)?)",
            query,
            re.IGNORECASE,
        )
        query_part_match = re.search(r"част[а-яё]*\s*(\d+)", query, re.IGNORECASE)
        query_part = query_part_match.group(1) if query_part_match else None

        pool = context_chunks
        if query_article:
            target = query_article.group(1)
            matched = [c for c in context_chunks if str(c.get("article_num", "")) == target]
            if matched:
                pool = matched

        query_stems = set(_content_stems(selection_text))
        wants_sanction = bool(
            re.search(r"ответствен|наказан|санкц|грозит|кара|накажут", query, re.IGNORECASE)
        )

        # Для вопроса-определения («что признается сделкой») основная норма —
        # статья с определяемым термином в заголовке («Понятие сделки»).
        definition_head = None
        definition_match = re.search(
            r"что\s+(?:такое\s+)?(?:призна[а-яё]*|понима[а-яё]*(?:\s+под)?|явля[а-яё]*|называ[а-яё]*)\s+([а-яё-]+)",
            selection_text,
            re.I,
        )
        if definition_match:
            definition_head = _stem(definition_match.group(1).lower())

        best_chunk = pool[0]
        best_score = float("-inf")

        for chunk in pool:
            body = str(chunk.get("text", ""))
            title = str(chunk.get("article_title", ""))
            part = str(chunk.get("part_num", "")).strip()

            body_stems = set(_content_stems(body))
            title_stems = set(_content_stems(title))
            title_stems_list = list(title_stems)
            body_overlap = (
                len(query_stems & body_stems) / len(query_stems) if query_stems else 0.0
            )
            title_overlap = (
                len(query_stems & title_stems) / len(query_stems) if query_stems else 0.0
            )

            score = 0.6 * body_overlap + 0.3 * title_overlap

            if definition_head and title_stems:
                is_definition_title = title_stems_list[0] == _stem("понятие") or len(title_stems_list) == 1
                if is_definition_title and definition_head in title_stems:
                    score += 0.5

            if part == "1":
                score += 0.15
            elif part.isdigit():
                score += max(0.0, 0.08 - 0.01 * int(part))

            if query_part and part == query_part:
                score += 0.3

            if wants_sanction and _extract_sanction(body):
                score += 0.15

            if re.search(r"ссылки на другие статьи|статья в редакции|дополнение пунктом", body, re.I):
                score -= 0.25
            if len(body) < 60:
                score -= 0.2

            score += 0.005 * float(chunk.get("score", 0.0))

            if score > best_score:
                best_score = score
                best_chunk = chunk

        return best_chunk

    @staticmethod
    def build_extractive_answer(
        query: str,
        context_chunks: List[Dict[str, Any]],
        max_quote_chars: int = 1800,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Собирает ответ непосредственно из текста нормы.
        Это fallback и одновременно гарантия того, что цитата совпадает с источником.
        """
        if not context_chunks:
            refusal = (
                "В предоставленных нормах законодательства РФ (ГК РФ и УК РФ) "
                "ответ на данный вопрос отсутствует."
            )
            return refusal, {"truncated": False, "primary": None}

        primary = LegalGenerator.select_primary_chunk(query, context_chunks)
        if primary is None:
            return "В предоставленных нормах ответ отсутствует.", {
                "truncated": False,
                "primary": None,
            }

        text = _normalize_ws(primary.get("text", ""))
        # Убираем технические хвосты парсера, которые не являются содержанием нормы.
        for pattern in (
            r"\s*Ссылки на другие статьи.*$",
            r"\s+Глава\s+\d+\.?\s*$",
            r"\s*\((?:В редакции|Дополнение пунктом|Статья в редакции|Введена)[^)]*\)\s*$",
            r"\s*©[^.]*\.",
            r"\s*(?:Система\s+)?ГАР\s*АНТ[^.]*\.",
            r"\s*Актуальную версию смотрите[^.]*\.",
            r"\s*Дата актуализации:[^.]*\.",
        ):
            cleaned = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
            if cleaned:
                text = cleaned
        truncated = False
        if len(text) > max_quote_chars:
            cut = text[:max_quote_chars]
            sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
            if sentence_end > 400:
                text = cut[: sentence_end + 1].strip()
            else:
                text = cut.rsplit(" ", 1)[0].strip() + "…"
            truncated = True

        citation = primary.get("full_citation") or (
            f"{primary.get('code', '')}, Статья {primary.get('article_num', '')}"
        )
        title = primary.get("article_title", "")
        header = f"{citation} — {title}" if title else citation

        # Смежные части той же статьи: нужны, чтобы «Итоговый ответ» был полным
        # (например, ч. 1 ст. 37 УК РФ + ч. 2 про превышение пределов).
        same_article = _same_article_chunks(primary, context_chunks)
        related = [
            chunk
            for chunk in same_article
            if chunk is not primary and str(chunk.get("text", "")) != str(primary.get("text", ""))
        ]

        sanction = _extract_sanction(text)
        sanction_citation = citation
        if not sanction:
            for chunk in related:
                extra_sanction = _extract_sanction(str(chunk.get("text", "")))
                if extra_sanction:
                    sanction = extra_sanction
                    sanction_citation = str(chunk.get("full_citation", citation))
                    break
        if sanction:
            label = "Санкция (из текста нормы)"
            value = sanction if sanction_citation == citation else f"{sanction} ({sanction_citation})"
        else:
            label = "Правовые последствия (из текста нормы)"
            if str(primary.get("code", "")).startswith("ГК"):
                value = "В приведённом фрагменте санкция не предусмотрена."
            else:
                value = "В приведённом фрагменте санкция не указана."

        final_answer = _build_final_answer(
            query=query,
            citation=citation,
            text=text,
            sanction=sanction,
            has_sanction=bool(sanction),
            code=str(primary.get("code", "")),
            related=related,
            sanction_citation=sanction_citation,
        )
        answer = (
            f"1. Применимая норма: {header}\n"
            f"2. Содержание нормы (дословно): «{text}»\n"
            f"3. {label}: {value}\n"
            f"4. Итоговый ответ: {final_answer}"
        )
        return answer, {"truncated": truncated, "primary": primary, "final_answer": final_answer}

    @staticmethod
    def postprocess_summary(
        text: str,
        context_chunks: List[Dict[str, Any]],
        max_chars: int = 500,
    ) -> str:
        """
        Чистит ответ модели от эха контекста, служебных блоков и обрывов.
        """
        result = (text or "").strip()
        result = re.sub(r"<\|im_end\|>", "", result).strip()

        cleaned_lines = []
        for line in result.splitlines():
            stripped = line.strip()
            if re.match(r"^\[\d+\]", stripped):
                continue
            if re.match(r"^(?:ГК|УК)\s*РФ\s*,\s*Статья", stripped, re.IGNORECASE):
                continue
            cleaned_lines.append(line)
        result = "\n".join(cleaned_lines).strip()
        result = re.sub(
            r"(?im)^\s*(?:Квалификация|Ответ)\s*:\s*",
            "",
            result,
        ).strip()

        # Убираем возможный четвёртый пункт, но не режем по числу внутри текста.
        result = re.split(r"\n\s*4[.)]\s+", result, maxsplit=1)[0].strip()

        if len(result) > max_chars:
            cut = result[:max_chars]
            sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
            if sentence_end > 200:
                result = cut[: sentence_end + 1].strip()
            else:
                result = cut.rsplit(" ", 1)[0].strip() + "…"

        return result

    @staticmethod
    def _summary_check(
        summary: str,
        context_chunks: List[Dict[str, Any]],
        primary_chunk: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Проверяет квалификацию и возвращает (ok, человекочитаемая причина отказа)."""
        if not summary or len(summary) < 10:
            return False, "модель вернула пустой или слишком короткий ответ"

        if summary.rstrip().endswith(("…", "...")):
            return False, "ответ модели обрывается"

        if re.search(r"в предоставленных нормах ответ отсутствует", summary, re.IGNORECASE):
            return False, "модель не нашла ответа в предоставленных нормах"

        # Опора — вся статья (все её части), а не только выбранный фрагмент.
        # Иначе законное дополнение из ч. 2 ст. 37 УК РФ отклоняется как «выдумка».
        support_chunks = _same_article_chunks(primary_chunk, context_chunks) if primary_chunk else context_chunks
        if not support_chunks:
            support_chunks = context_chunks

        if _is_context_echo(summary, support_chunks):
            return False, "модель переписала фрагмент вместо ответа"

        # Нумерованный список допустим, только если каждый пункт — законченное
        # предложение с предикатом, а не обрывок вроде «Не сопряженного с насилием…».
        list_items = [
            line.strip()
            for line in summary.splitlines()
            if re.match(r"^\s*\d+[.)]\s+", line)
        ]
        if list_items and not all(FINITE_VERB_RE.search(item) for item in list_items):
            return False, "пункты ответа модели не являются законченными предложениями"

        primary_article = str(primary_chunk.get("article_num", "")) if primary_chunk else ""
        primary_code = str(primary_chunk.get("code", "")) if primary_chunk else ""

        if primary_chunk:
            cited = _extract_citations(summary)
            if cited and not any(
                item["article"] == primary_article
                and (not item["code"] or item["code"] == primary_code)
                for item in cited
            ):
                return False, "модель сослалась на другую статью"

        support_text = " ".join(_context_texts(support_chunks)).lower()
        summary_lower = summary.lower()
        for pattern, article, label in CROSS_NORM_MARKERS:
            if re.search(pattern, summary_lower) and article != primary_article and not re.search(
                pattern, support_text
            ):
                return False, f"модель добавила институт из другой нормы: {label}"

        # Ответ не должен «переезжать» на соседнюю статью: сравниваем смысловую
        # опору с выбранной статьёй и с другими нормами из top-k.
        if primary_chunk:
            primary_support = _support_score(summary, support_chunks)
            groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
            for chunk in context_chunks:
                key = (
                    str(chunk.get("code", "")).strip(),
                    str(chunk.get("article_num", "")).strip(),
                )
                if key == (primary_code, primary_article):
                    continue
                groups.setdefault(key, []).append(chunk)
            best_other_score = 0.0
            best_other_label = ""
            for (code, article), group in groups.items():
                score = _support_score(summary, group)
                if score > best_other_score:
                    best_other_score = score
                    best_other_label = f"{code}, статья {article}"
            if best_other_score > primary_support + 0.05:
                return False, f"модель опирается на другую норму: {best_other_label}"

        unsupported_sanctions = _unsupported_sanctions(summary, support_chunks)
        if unsupported_sanctions:
            return False, (
                "модель назвала санкцию, которой нет в тексте нормы: "
                + ", ".join(unsupported_sanctions)
            )

        unsupported_numbers = _unsupported_numbers(summary, support_chunks)
        if unsupported_numbers:
            return False, (
                "модель назвала число/срок, которых нет в тексте нормы: "
                + ", ".join(unsupported_numbers)
            )

        # Не разрешаем модели добавлять юридические термины, которых нет в статье:
        # именно так появляются «опекун», «надзор», «лишение свободы» из чужой статьи.
        summary_stems = set(_content_stems(summary))
        article_stems = set(
            _content_stems(
                " ".join(
                    f"{chunk.get('article_title', '')} {chunk.get('text', '')}"
                    for chunk in support_chunks
                )
            )
        )
        unsupported = summary_stems - article_stems
        if summary_stems and len(unsupported) / len(summary_stems) > 0.25:
            return False, "модель добавила термины, которых нет в тексте статьи"

        support = _support_score(summary, support_chunks)
        if support < 0.4:
            return False, f"низкая смысловая опора на норму ({support:.2f} < 0.4)"

        return True, ""

    @staticmethod
    def _summary_is_supported(
        summary: str,
        context_chunks: List[Dict[str, Any]],
        primary_chunk: Optional[Dict[str, Any]] = None,
    ) -> bool:
        supported, _ = LegalGenerator._summary_check(summary, context_chunks, primary_chunk)
        return supported

    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        answer_mode: str = "hybrid",
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Генерация ответа с замером времени и контролем Faithfulness.

        answer_mode:
        - "grounded" — только экстрактивный ответ по тексту нормы;
        - "hybrid"   — экстрактивный ответ + краткая квалификация Qwen, если она проверяема;
        - "llm"      — более развёрнутый сгенерированный ответ (2–4 предложения) под тем же guard;
                       основной ответ и `final_answer` остаются grounded, при отказе — fallback.
        """
        if answer_mode not in {"grounded", "hybrid", "llm"}:
            answer_mode = "hybrid"

        extractive_answer, extractive_meta = self.build_extractive_answer(query, context_chunks)
        answer_kind = "extractive"
        generated_tokens = 0
        generation_time = 0.0
        peak_vram = 0.0
        qualification_rejected = False
        # Генеративный ответ Qwen (если вызывался). Не влияет на основной grounded answer.
        generated_answer: Optional[str] = None
        generated_answer_supported: Optional[bool] = None
        generated_answer_warning: Optional[str] = None
        generated_answer_explanation: Optional[str] = None

        if not context_chunks:
            answer = extractive_answer
            answer_kind = "refusal"
        elif answer_mode == "grounded":
            answer = extractive_answer
        else:
            prompt = self.format_prompt(query, context_chunks, answer_mode=answer_mode)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            mode_max_tokens = 384 if answer_mode == "llm" else max_new_tokens

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t0 = time.time()
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=mode_max_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generation_time = time.time() - t0
            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                if torch.cuda.is_available()
                else 0.0
            )

            input_len = inputs["input_ids"].shape[1]
            gen_tokens = outputs[0][input_len:]
            generated_tokens = len(gen_tokens)
            raw_summary = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            summary = self.postprocess_summary(
                raw_summary,
                context_chunks,
                max_chars=900 if answer_mode == "llm" else 500,
            )
            generated_answer = summary or None
            primary_chunk = extractive_meta.get("primary")
            supported, rejection_reason = self._summary_check(
                summary, context_chunks, primary_chunk
            )
            if supported:
                label = "Генеративный ответ (проверен)" if answer_mode == "llm" else "Квалификация"
                answer = f"{extractive_answer}\n\n{label}: {summary}"
                answer_kind = "extractive+llm"
                generated_answer_supported = True
                generated_answer_warning = None
                generated_answer_explanation = None
            else:
                answer = extractive_answer
                answer_kind = "extractive_fallback"
                qualification_rejected = True
                generated_answer_supported = False
                generated_answer_warning = "Ответ недостоверный: не прошёл FaithfulnessGuard."
                generated_answer_explanation = (
                    f"Причина отказа guard: {rejection_reason}. "
                    "Используйте дословную норму и «Итоговый ответ»."
                )

        faithfulness = self.verify_faithfulness(answer, context_chunks)
        if answer_kind in {"extractive", "extractive+llm", "extractive_fallback"}:
            # Для экстрактивного ответа это ожидаемое поведение, а не «пересказ контекста».
            if faithfulness["status"] == "EXTRACTIVE_ECHO":
                faithfulness["status"] = "EXTRACTIVE_GROUNDED"
                faithfulness["faithfulness_score"] = 1.0

        speed = generated_tokens / generation_time if generation_time > 0 else 0.0

        final_answer = extractive_meta.get("final_answer", "")
        if answer_kind == "refusal":
            final_answer = answer

        stats = {
            "generation_time_sec": round(generation_time, 3),
            "generated_tokens": generated_tokens,
            "tokens_per_sec": round(speed, 1),
            "vram_allocated_mb": peak_vram,
            "answer_kind": answer_kind,
            "final_answer": final_answer,
            "generated_answer": generated_answer,
            "generated_answer_supported": generated_answer_supported,
            "generated_answer_warning": generated_answer_warning,
            "generated_answer_explanation": generated_answer_explanation,
            "truncated": bool(extractive_meta.get("truncated", False)),
            "qualification_rejected": qualification_rejected,
            "primary_citation": (
                extractive_meta.get("primary", {}).get("full_citation")
                if extractive_meta.get("primary")
                else None
            ),
            "faithfulness": faithfulness,
        }

        return answer, stats

    def verify_faithfulness(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Проверка верности контексту и отсутствие выдумок:
        1. Извлекает упоминания статей с кодексом и частью.
        2. Сверяет их с контекстом.
        3. Проверяет санкции, числа и смысловое покрытие ответа.
        """
        is_refusal = any(pattern in answer.lower() for pattern in REFUSAL_PATTERNS)
        structured = _is_structured_extractive(answer)

        # В структурированном экстрактивном ответе ссылки внутри кавычек — это
        # часть цитаты источника, а не утверждения модели. Проверяем только шапку.
        if structured:
            header = answer.strip().splitlines()[0] if answer.strip() else ""
            cited = _extract_citations(header)
        else:
            cited = _extract_citations(answer)
        context = []
        for chunk in context_chunks:
            article = str(chunk.get("article_num", "")).strip()
            code = str(chunk.get("code", "")).strip()
            part = str(chunk.get("part_num", "")).strip()
            if article:
                context.append({"code": code, "article": article, "part": part})

        context_articles = {item["article"] for item in context}
        cited_articles = {item["article"] for item in cited}

        verified = []
        hallucinated = []
        for item in cited:
            matched = False
            for ctx in context:
                if ctx["article"] != item["article"]:
                    continue
                if item["code"] and ctx["code"] and item["code"] != ctx["code"]:
                    continue
                if item["part"] and ctx["part"] and item["part"] != ctx["part"]:
                    continue
                matched = True
                break
            if matched:
                verified.append(item["article"])
            else:
                hallucinated.append(item["article"])

        verified = sorted(set(verified))
        hallucinated = sorted(set(hallucinated))

        unsupported_numbers = _unsupported_numbers(answer, context_chunks)
        unsupported_sanctions = _unsupported_sanctions(answer, context_chunks)
        support = _support_score(answer, context_chunks)
        echo_detected = False if structured else _is_context_echo(answer, context_chunks, cited)

        if is_refusal:
            status = "REFUSAL_GROUNDED"
            score = 1.0
        elif not cited_articles:
            status = "NO_CITATIONS"
            score = 0.5
        elif not verified:
            status = "HALLUCINATION_DETECTED"
            score = 0.0
        elif hallucinated:
            status = "PARTIALLY_VERIFIED"
            score = len(verified) / len(cited_articles)
        elif structured and not unsupported_numbers and not unsupported_sanctions:
            status = "EXTRACTIVE_GROUNDED"
            score = 1.0
        elif echo_detected:
            status = "EXTRACTIVE_ECHO"
            score = 0.8
        elif unsupported_numbers or unsupported_sanctions:
            status = "PARTIALLY_VERIFIED"
            score = 0.5
        elif support >= 0.25:
            status = "VERIFIED"
            score = 1.0
        else:
            status = "PARTIALLY_VERIFIED"
            score = 0.5

        return {
            "faithfulness_score": round(score, 2),
            "status": status,
            "cited_articles": sorted(cited_articles),
            "verified_articles": verified,
            "hallucinated_articles": hallucinated,
            "context_articles": sorted(context_articles),
            "support_score": round(support, 2),
            "echo_detected": echo_detected,
            "unsupported_numbers": unsupported_numbers,
            "unsupported_sanctions": unsupported_sanctions,
        }
