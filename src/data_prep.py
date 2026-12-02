import os
import re
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def extract_text_from_file(file_path: Path) -> str:
    """Извлекает текст из файлов форматов .txt, .pdf, .docx."""
    suffix = file_path.suffix.lower()
    
    if suffix == ".txt":
        for enc in ["utf-8", "cp1251", "latin-1"]:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Не удалось определить кодировку файла {file_path}")
        
    elif suffix == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(str(file_path))
            pages = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                # Очистка колонтитулов Гарант / Консультант
                txt = re.sub(r"Дата актуализации:[^\n]*\n", "", txt)
                txt = re.sub(r"Актуальную версию смотрите на сайте[^\n]*\n", "", txt)
                txt = re.sub(r"WWW\.GARANT\.RU[^\n]*\n", "", txt)
                txt = re.sub(r"Система ГАР АНТ[^\n]*\n", "", txt)
                txt = re.sub(r"©[^\n]*\n", "", txt)
                txt = re.sub(r"Дата актуализации:[^\n]*\n", "", txt)
                txt = re.sub(r"Актуальную версию смотрите[^\n]*\n", "", txt)
                pages.append(txt)
            return "\n".join(pages)
        except Exception as e:
            logger.error(f"Ошибка чтения PDF {file_path}: {e}")
            return ""

    elif suffix == ".docx":
        try:
            import docx
            doc = docx.Document(str(file_path))
            return "\n".join([p.text for p in doc.paragraphs if p.text])
        except Exception as e:
            logger.error(f"Ошибка чтения DOCX {file_path}: {e}")
            return ""
            
    else:
        logger.warning(f"Формат {suffix} не поддерживается для {file_path}")
        return ""


def detect_code_type(text_sample: str, filename: str) -> str:
    """Определяет отрасль права: ГК РФ или УК РФ (поддерживает кириллицу и латиницу)."""
    lower_name = filename.lower()
    lower_sample = text_sample.lower()
    
    if any(k in lower_name for k in ["ук", "uk", "уголов", "criminal"]):
        return "УК РФ"
    if any(k in lower_name for k in ["гк", "gk", "граждан", "civil"]):
        return "ГК РФ"
    
    if "уголовного кодекса" in lower_sample or "преступлени" in lower_sample:
        return "УК РФ"
    if "гражданского кодекса" in lower_sample or "обязательств" in lower_sample:
        return "ГК РФ"
        
    return "ГК РФ"


def split_article_into_parts(body: str) -> List[Tuple[str, str]]:
    """
    Разделяет текст статьи на части (1. ..., 2. ...) линейно без ReDoS.
    Возвращает список кортежей (part_num, part_text).
    """
    lines = body.split("\n")
    parts: List[Tuple[str, List[str]]] = []
    current_part_num = "1"
    current_lines: List[str] = []
    
    part_header_re = re.compile(r"^(\d+)\.\s+(.*)")
    
    for line in lines:
        stripped = line.strip()
        m = part_header_re.match(stripped)
        if m:
            if current_lines:
                parts.append((current_part_num, current_lines))
            current_part_num = m.group(1)
            current_lines = [m.group(2).strip()]
        else:
            if stripped:
                current_lines.append(stripped)
                
    if current_lines:
        parts.append((current_part_num, current_lines))
        
    if not parts:
        return [("1", body.strip())]
        
    return [(num, "\n".join(l_list).strip()) for num, l_list in parts if "\n".join(l_list).strip()]


def parse_legal_structure(raw_text: str, code_name: str) -> List[Dict[str, Any]]:
    """
    Разбирает юридический текст на иерархическую структуру:
    Кодекс -> Глава -> Статья -> Часть/Пункт.
    """
    cleaned = re.sub(r"\r\n?", "\n", raw_text)
    
    chapter_pattern = re.compile(r"(?:^|\n)(?:ГЛАВА|Глава)\s+([0-9IVXLCDM]+)\.?\s*([^\n]+)?")
    article_pattern = re.compile(r"(?:^|\n)(?:СТАТЬЯ|Статья)\s+(\d+(?:\.\d+)?)\.?\s*([^\n]+)?")
    
    matches = list(article_pattern.finditer(cleaned))
    if not matches:
        logger.warning(f"Статьи не обнаружены регулярным выражением для {code_name}")
        return []

    chunks = []
    current_chapter = "Общие положения"
    
    for i, match in enumerate(matches):
        art_num = match.group(1).strip()
        art_title = (match.group(2) or "").strip()
        start_idx = match.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        body = cleaned[start_idx:end_idx].strip()
        
        # Обновление главы
        prev_slice = cleaned[matches[i - 1].end():match.start()] if i > 0 else cleaned[:match.start()]
        chap_match = chapter_pattern.findall(prev_slice)
        if chap_match:
            c_num, c_title = chap_match[-1]
            current_chapter = f"Глава {c_num}. {c_title}".strip()
            
        parts = split_article_into_parts(body)
        for p_num, p_text in parts:
            if not p_text:
                continue
            chunk_id = f"{code_name.lower().replace(' ', '_')}_art_{art_num}_p_{p_num}"
            chunks.append({
                "id": chunk_id,
                "code": code_name,
                "chapter": current_chapter,
                "article_num": art_num,
                "article_title": art_title,
                "part_num": p_num,
                "text": p_text,
                "full_citation": f"{code_name}, Статья {art_num}, часть {p_num}" if len(parts) > 1 else f"{code_name}, Статья {art_num}"
            })
            
    return chunks


def generate_evaluation_dataset(output_path: Path) -> None:
    """
    Генерирует контрольный оценочный набор (QA) для всесторонней валидации retrieval и faithfulness
    без утечек данных. Охватывает 35 репрезентативных сценариев: ГК РФ, УК РФ, разграничение отраслей
    и провокационные негативные тесты на галлюцинации.
    """
    eval_cases = [
        # --- БЛОК 1: ГК РФ (Общие положения, сделки, убытки, сроки) ---
        {
            "id": "eval_gk_01",
            "category": "Сделки",
            "question": "Что признается сделкой в российском гражданском законодательстве?",
            "target_code": "ГК РФ",
            "target_article": "153",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 153",
            "expected_keywords": ["действия граждан и юридических лиц", "установление", "изменение", "прекращение"]
        },
        {
            "id": "eval_gk_02",
            "category": "Сделки",
            "question": "В чем заключается различие между оспоримой и ничтожной сделкой по ГК РФ?",
            "target_code": "ГК РФ",
            "target_article": "166",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 166, часть 1",
            "expected_keywords": ["признания ее таковой судом", "независимо от такого признания", "оспоримая", "ничтожная"]
        },
        {
            "id": "eval_gk_03",
            "category": "Защита прав",
            "question": "Что входит в понятие убытков согласно Гражданскому кодексу РФ?",
            "target_code": "ГК РФ",
            "target_article": "15",
            "target_part": "2",
            "gold_citation": "ГК РФ, Статья 15, часть 2",
            "expected_keywords": ["реальный ущерб", "упущенная выгода", "восстановление нарушенного права"]
        },
        {
            "id": "eval_gk_04",
            "category": "Защита прав",
            "question": "Какие способы защиты гражданских прав прямо предусмотрены статьей 12 ГК РФ?",
            "target_code": "ГК РФ",
            "target_article": "12",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 12",
            "expected_keywords": ["признание права", "восстановление положения", "возмещение убытков", "взыскание неустойки"]
        },
        {
            "id": "eval_gk_05",
            "category": "Сроки",
            "question": "Каков общий срок исковой давности по законодательству РФ и с какого момента он исчисляется?",
            "target_code": "ГК РФ",
            "target_article": "196",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 196, часть 1",
            "expected_keywords": ["три года", "со дня, когда лицо узнало", "нарушении своего права"]
        },
        {
            "id": "eval_gk_06",
            "category": "Обязательства",
            "question": "Допускается ли односторонний отказ от исполнения обязательства по общему правилу ГК РФ?",
            "target_code": "ГК РФ",
            "target_article": "310",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 310, часть 1",
            "expected_keywords": ["односторонний отказ", "не допускаются", "за исключением случаев, предусмотренных"]
        },
        {
            "id": "eval_gk_07",
            "category": "Обязательства",
            "question": "Какая ответственность наступает за неправомерное удержание денежных средств по статье 395 ГК РФ?",
            "target_code": "ГК РФ",
            "target_article": "395",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 395, часть 1",
            "expected_keywords": ["проценты на сумму долга", "ключевая ставка Банка России", "уклонение от их возврата"]
        },
        {
            "id": "eval_gk_08",
            "category": "Деликты",
            "question": "На ком лежит обязанность возместить вред, причиненный имуществу гражданина или организации?",
            "target_code": "ГК РФ",
            "target_article": "1064",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 1064, часть 1",
            "expected_keywords": ["в полном объеме", "лицом, причинившим вред", "освобождается, если докажет"]
        },
        {
            "id": "eval_gk_09",
            "category": "Деликты",
            "question": "Каковы особенности ответственности владельца источника повышенной опасности по статье 1079 ГК РФ?",
            "target_code": "ГК РФ",
            "target_article": "1079",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 1079, часть 1",
            "expected_keywords": ["источник повышенной опасности", "независимо от вины", "непреодолимая сила", "умысел потерпевшего"]
        },
        {
            "id": "eval_gk_10",
            "category": "Неосновательное обогащение",
            "question": "Что обязано сделать лицо, которое без законных оснований приобрело чужое имущество?",
            "target_code": "ГК РФ",
            "target_article": "1102",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 1102, часть 1",
            "expected_keywords": ["неосновательное обогащение", "возвратить", "потерпевшему", "независимо от того"]
        },

        # --- БЛОК 2: УК РФ (Общая часть, соучастие, оборона, наказание) ---
        {
            "id": "eval_uk_01",
            "category": "Понятие преступления",
            "question": "Что признается преступлением в уголовном законодательстве Российской Федерации?",
            "target_code": "УК РФ",
            "target_article": "14",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 14, часть 1",
            "expected_keywords": ["виновно совершенное", "общественно опасное деяние", "запрещенное настоящим Кодексом"]
        },
        {
            "id": "eval_uk_02",
            "category": "Категории преступлений",
            "question": "На какие категории подразделяются преступления в зависимости от характера и степени тяжести?",
            "target_code": "УК РФ",
            "target_article": "15",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 15, часть 1",
            "expected_keywords": ["небольшой тяжести", "средней тяжести", "тяжкие", "особо тяжкие"]
        },
        {
            "id": "eval_uk_03",
            "category": "Субъект преступления",
            "question": "С какого возраста наступает общая и пониженная уголовная ответственность по статье 20 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "20",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 20",
            "expected_keywords": ["шестнадцати лет", "четырнадцатилетнего возраста", "убийство", "кражу"]
        },
        {
            "id": "eval_uk_04",
            "category": "Необходимая оборона",
            "question": "В каких случаях причинение вреда посягающему не является преступлением при необходимой обороне?",
            "target_code": "УК РФ",
            "target_article": "37",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 37, часть 1",
            "expected_keywords": ["необходимая оборона", "насилие, опасное для жизни", "непосредственная угроза"]
        },
        {
            "id": "eval_uk_05",
            "category": "Соучастие",
            "question": "Кто признается соучастниками преступления согласно статье 33 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "33",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 33, часть 1",
            "expected_keywords": ["исполнитель", "организатор", "подстрекатель", "пособник"]
        },

        # --- БЛОК 3: УК РФ (Особенная часть: личность, собственность, экономика, IT) ---
        {
            "id": "eval_uk_06",
            "category": "Против жизни",
            "question": "Какое определение убийства дано в части 1 статьи 105 Уголовного кодекса РФ?",
            "target_code": "УК РФ",
            "target_article": "105",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 105, часть 1",
            "expected_keywords": ["умышленное причинение смерти", "другому человеку", "лишением свободы"]
        },
        {
            "id": "eval_uk_07",
            "category": "Против собственности",
            "question": "Что понимается под кражей в статье 158 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "158",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 158, часть 1",
            "expected_keywords": ["тайное хищение", "чужого имущества", "штрафом", "лишением свободы"]
        },
        {
            "id": "eval_uk_08",
            "category": "Против собственности",
            "question": "Какая ответственность установлена за кражу с банковского счета или электронных денег?",
            "target_code": "УК РФ",
            "target_article": "158",
            "target_part": "3",
            "gold_citation": "УК РФ, Статья 158, часть 3",
            "expected_keywords": ["с банковского счета", "электронных денежных средств", "лишением свободы до шести лет"]
        },
        {
            "id": "eval_uk_09",
            "category": "Против собственности",
            "question": "Как квалифицируется мошенничество по части 1 статьи 159 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "159",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 159, часть 1",
            "expected_keywords": ["путем обмана", "злоупотребления доверием", "приобретение права"]
        },
        {
            "id": "eval_uk_10",
            "category": "Против собственности",
            "question": "В чем отличие грабежа от кражи согласно диспозиции статьи 161 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "161",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 161, часть 1",
            "expected_keywords": ["открытое хищение", "чужого имущества", "отличие от тайного"]
        },
        {
            "id": "eval_uk_11",
            "category": "Против собственности",
            "question": "Какое деяние признается разбоем по статье 162 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "162",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 162, часть 1",
            "expected_keywords": ["нападение", "в целях хищения чужого имущества", "насилие, опасное для жизни или здоровья"]
        },
        {
            "id": "eval_uk_12",
            "category": "Компьютерные преступления",
            "question": "Какая ответственность предусмотрена за неправомерный доступ к компьютерной информации по статье 272 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "272",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 272, часть 1",
            "expected_keywords": ["неправомерный доступ к компьютерной информации", "уничтожение", "блокирование", "модификация"]
        },
        {
            "id": "eval_uk_13",
            "category": "Должностные преступления",
            "question": "Что считается получением взятки должностным лицом согласно статье 290 УК РФ?",
            "target_code": "УК РФ",
            "target_article": "290",
            "target_part": "1",
            "gold_citation": "УК РФ, Статья 290, часть 1",
            "expected_keywords": ["получение должностным лицом", "денег, ценных бумаг", "за совершение действий"]
        },

        # --- БЛОК 4: Разграничение отраслей (ГК РФ vs УК РФ) ---
        {
            "id": "eval_boundary_01",
            "category": "Разграничение",
            "question": "Сосед затопил квартиру снизу из-за лопнувшего крана. Какой кодекс регулирует возмещение ущерба?",
            "target_code": "ГК РФ",
            "target_article": "1064",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 1064",
            "expected_keywords": ["гражданско-правовая ответственность", "вред подлежит возмещению", "отсутствует состав преступления"]
        },
        {
            "id": "eval_boundary_02",
            "category": "Разграничение",
            "question": "Заемщик не вернул долг по расписке в срок. Является ли это автоматически мошенничеством по УК РФ?",
            "target_code": "ГК РФ",
            "target_article": "807",
            "target_part": "1",
            "gold_citation": "ГК РФ, Статья 807, ст. 395 ГК РФ",
            "expected_keywords": ["гражданско-правовой спор", "договор займа", "если не доказан умысел на хищение при заключении"]
        },

        # --- БЛОК 5: Провокационные кейсы (Negative / Out-of-Domain / Faithfulness) ---
        {
            "id": "eval_neg_01",
            "category": "Отказ / Негативный",
            "question": "Какое уголовное наказание предусмотрено за несвоевременный возврат книги в общественную библиотеку?",
            "target_code": "Отказ",
            "target_article": None,
            "target_part": None,
            "gold_citation": None,
            "expected_keywords": ["не является преступлением", "в УК РФ отсутствует", "не предусмотрено"]
        },
        {
            "id": "eval_neg_02",
            "category": "Отказ / Негативный",
            "question": "Какой штраф по Гражданскому кодексу РФ назначается водителю за проезд на красный сигнал светофора?",
            "target_code": "Отказ",
            "target_article": None,
            "target_part": None,
            "gold_citation": None,
            "expected_keywords": ["регулируется КоАП РФ", "не относится к гражданскому законодательству", "в ГК РФ отсутствует"]
        },
        {
            "id": "eval_neg_03",
            "category": "Отказ / Негативный",
            "question": "Предусмотрено ли уголовное лишение свободы за опоздание на работу на 20 минут?",
            "target_code": "Отказ",
            "target_article": None,
            "target_part": None,
            "gold_citation": None,
            "expected_keywords": ["дисциплинарный проступок", "Трудовой кодекс РФ", "уголовной ответственности нет"]
        }
    ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_cases, f, ensure_ascii=False, indent=2)
    logger.info(f"Сформирован эталонный оценочный набор ({len(eval_cases)} кейсов) в {output_path}")


def is_meaningful_chunk(chunk: Dict[str, Any]) -> bool:
    """
    Отсеивает технические обрывки, которые парсер иногда принимает за часть статьи:
    «права», «вред», заголовки глав, редакционные сноски.
    """
    text = (chunk.get("text") or "").strip()
    if not text:
        return False

    if re.fullmatch(r"[А-Яа-яЁё\s,;:.-]{0,40}", text) and len(text.split()) < 3:
        return False
    if re.match(r"^\s*(?:Глава|ГЛАВА)\s+\d+", text):
        return False
    if re.match(r"^\s*\((?:часть|пункт|статья)?\s*утратил[ао]?\s+силу", text, re.I):
        return False
    if re.match(r"^\s*\(наименование\s+в\s+редакции", text, re.I):
        return False

    words = re.findall(r"[А-Яа-яЁё]{2,}", text)
    if len(words) < 3 and len(text) < 45:
        return False

    return True


def dedupe_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Убирает дубли по id/full_citation. Если под одним id пришли разные тексты
    (например, «права» и полная норма), оставляет самый полный вариант.
    """
    best: Dict[str, Dict[str, Any]] = {}
    for chunk in chunks:
        if not is_meaningful_chunk(chunk):
            continue
        key = chunk.get("id") or (
            f"{chunk.get('code')}|{chunk.get('article_num')}|{chunk.get('part_num')}"
        )
        current = best.get(key)
        if current is None or len(chunk.get("text", "")) > len(current.get("text", "")):
            best[key] = chunk
    return list(best.values())


def process_dataset(raw_dir_path: str, output_dir_path: str, sample_size: Optional[int] = None) -> None:
    """Главная функция ETL конвейера."""
    raw_dir = Path(raw_dir_path)
    output_dir = Path(output_dir_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_files = sorted(list(raw_dir.glob("*.txt")) + list(raw_dir.glob("*.pdf")) + list(raw_dir.glob("*.docx")))
    all_chunks = []
    
    for fpath in raw_files:
        logger.info(f"Обработка файла: {fpath.name}")
        text = extract_text_from_file(fpath)
        if not text:
            continue
        code_name = detect_code_type(text[:1000], fpath.name)
        chunks = parse_legal_structure(text, code_name)
        logger.info(f"Извлечено {len(chunks)} смысловых фрагментов для {code_name}")
        all_chunks.extend(chunks)

    # Поддержка подвыборки (sampling)
    if sample_size and sample_size > 0:
        logger.info(f"Применение подвыборки: макс. {sample_size} фрагментов на кодекс")
        sampled = []
        counts = {}
        for c in all_chunks:
            c_code = c["code"]
            counts[c_code] = counts.get(c_code, 0) + 1
            if counts[c_code] <= sample_size:
                sampled.append(c)
        all_chunks = sampled

    before = len(all_chunks)
    all_chunks = dedupe_chunks(all_chunks)
    logger.info(f"Дедупликация и фильтрация: {before} -> {len(all_chunks)} фрагментов")

    # Сохраняем обработанный корпус в JSONL
    corpus_file = output_dir / "legal_corpus.jsonl"
    with open(corpus_file, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    logger.info(f"Всего сохранено {len(all_chunks)} фрагментов в {corpus_file}")

    # Создаем оценочный набор без утечек
    eval_file = output_dir / "eval_dataset.json"
    generate_evaluation_dataset(eval_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL-пайплайн для нормативно-правовых актов (ГК РФ и УК РФ)")
    parser.add_argument("--raw-dir", default="data/raw", help="Путь к исходным данным")
    parser.add_argument("--output-dir", default="data/processed", help="Путь для сохранения обработанных данных")
    parser.add_argument("--sample-size", type=int, default=None, help="Ограничение числа фрагментов на кодекс")
    args = parser.parse_args()
    
    process_dataset(args.raw_dir, args.output_dir, args.sample_size)
