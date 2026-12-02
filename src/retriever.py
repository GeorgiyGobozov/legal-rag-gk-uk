import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import re
import json
import math
import pickle
import logging
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from nltk.stem.snowball import RussianStemmer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

_stemmer = RussianStemmer()

LEGAL_SYNONYM_PATTERNS = [
    # Убийство и причинение смерти
    (r"(?:убил[а-я]*|убийств[а-я]*|лишил[а-я]* жизни|завалил[а-я]*|прикончил[а-я]*|зарезал[а-я]*|задушил[а-я]*|отравил[а-я]*|смерть человека)", "убийство умышленное причинение смерти другому человеку статья 105 УК РФ"),
    # Причинение вреда здоровью и ножевые ранения
    (r"(?:пырнул[а-я]*|ножев[а-я]*|порезал[а-я]*|порез[а-я]*|избил[а-я]*|нанес[а-я]* удар[а-я]*|побо[ие][а-я]*|травм[а-я]*|вред[а-я]* здоровь[а-я]*|сломал[а-я]*)", "умышленное причинение тяжкого вреда здоровью статья 111 причинение тяжкого вреда по неосторожности статья 118 побои статья 116 УК РФ"),
    # Экстремизм и разжигание вражды
    (r"(?:разжиган[а-я]*|межнациональн[а-я]* розн[а-я]*|экстремизм[а-я]*|возбуждени[а-я]* ненавист[а-я]*|вражд[а-я]*|расизм[а-я]*|нацизм[а-я]*)", "возбуждение ненависти либо вражды а равно унижение человеческого достоинства экстремизм статья 282 УК РФ"),
    # Угроза убийством или расправой
    (r"(?:угрожа[а-я]* убить|угроз[а-я]* расправ[а-я]*|угроз[а-я]* убийств[а-я]*)", "угроза убийством или причинением тяжкого вреда здоровью статья 119 УК РФ"),
    # Вымогательство и рэкет
    (r"(?:вымогат[а-я]*|шантаж[а-я]*|рэкет[а-я]*)", "вымогательство под угрозой применения насилия статья 163 УК РФ"),
    # Хулиганство
    (r"(?:хулиган[а-я]*|дебош[а-я]*|драк[а-я]*)", "хулиганство грубое нарушение общественного порядка статья 213 УК РФ"),
    # Самооборона
    (r"(?:самооборон[а-я]*|защищал[а-я]*ся|оборонял[а-я]*ся)", "необходимая оборона статья 37 УК РФ"),
    # Половые преступления
    (r"(?:изнасилован[а-я]*|изнасиловал[а-я]*|сексуальн[а-я]* насили[а-я]*)", "изнасилование насильственные действия сексуального характера статья 131 статья 132 УК РФ"),
    # Повреждение и уничтожение имущества
    (r"(?:разбил[а-я]* чуж[а-я]*|сломал[а-я]* чуж[а-я]*|повредил[а-я]*|уничтожил[а-я]* имущество|порча имущества)", "умышленные уничтожение или повреждение имущества статья 167 УК РФ возмещение вреда статья 1064 ГК РФ"),
    # Защита прав потребителей и возврат товара
    (r"(?:бракованн[а-я]*|некачественн[а-я]* товар[а-я]*|вернуть товар[а-я]*)", "права покупателя в случае продажи товара ненадлежащего качества статья 503 статья 475 ГК РФ"),
    # Наследование
    (r"(?:наследств[а-я]*|завещан[а-я]*|вступить в наследство)", "наследование по закону и по завещанию статья 1111 статья 1142 ГК РФ"),
    # Наркотические вещества и сленг (гаш, гашиш, закладка, трава, меф, наркота)
    (r"\b(?:гаш(?:иш[а-я]*|а|у|ем|е)?|наркот[а-я]*|трав(?:а|ы|е|у|ой|ам|ами|ах)|марихуан[а-я]*|закладк[а-я]*|меф(?:едрон[а-я]*)?|соли)\b", "незаконные приобретение хранение без цели сбыта наркотических средств статья 228 УК РФ"),
    # Оружие и боеприпасы
    (r"\b(?:ствол[а-я]*|пушк(?:а|и|е|у|ой|ам|ами|ах)|патрон[а-я]*|пистолет[а-я]*|ружь[а-я]*|оружи[а-я]*)\b", "незаконный оборот оружия боеприпасов статья 222 УК РФ"),
    # Мошенничество и обман
    (r"(?:кинул[а-я]*|развел[а-я]*|надул[а-я]*|лохотрон[а-я]*|мошенни[а-я]*)", "мошенничество хищение чужого имущества путем обмана статья 159 УК РФ"),
    # ДТП и аварии
    (r"(?:дтп|авари[а-я]*|сбил[а-я]* пешеход[а-я]*|наезд[а-я]*)", "нарушение правил дорожного движения статья 264 УК РФ источник повышенной опасности статья 1079 ГК РФ"),
    # Взятка
    (r"(?:взятк[а-я]*|откат[а-я]*|подкуп[а-я]*)", "получение дача взятки должностным лицом статья 290 статья 291 УК РФ"),
    # Кража
    (r"(?:украл[а-я]*|своровал[а-я]*|стянул[а-я]*|стырил[а-я]*|краж[а-я]*)", "кража тайное хищение чужого имущества статья 158 УК РФ"),
    # Грабеж
    (r"(?:ограбил[а-я]*|грабеж[а-я]*|гопстоп)", "грабеж открытое хищение чужого имущества статья 161 УК РФ"),
    # Угон
    (r"(?:угон[а-я]*|угнал[а-я]*)", "неправомерное завладение автомобилем без цели хищения статья 166 УК РФ"),
    # Затопление жилья
    (r"(?:затоп[а-я]*|залил[а-я]*|протечк[а-я]*)", "возмещение вреда причиненного имуществу статья 1064 ГК РФ"),
    # Долги по расписке
    (r"(?:расписк[а-я]*|не отда[её]т долг[а-я]*|за[её]м[а-я]*)", "договор займа неисполнение обязательств статья 807 статья 808 статья 309 ГК РФ"),
]

# Паттерны тем, заведомо выходящих за рамки ГК РФ и УК РФ (визы, кулинария, погода, расписания, IT)
OUT_OF_DOMAIN_PATTERNS = [
    r"(?:виз[а-ыу]|визовый|шенген|загранпаспорт|посольств[а-я]*|консульств[а-я]*)",
    r"(?:рецепт[а-я]*|испечь|сварить|приготовить блюдо|кулинар[а-я]*|пирог[а-я]*|шарлотк[а-я]*)",
    r"(?:погод[а-я]*|температур[а-я]* воздуха|прогноз погоды|осадки)",
    r"(?:билет[а-я]* на поезд|авиабилет[а-я]*|расписание электричек)",
    r"(?:программирован[а-я]*|установить windows|код на python)",
    r"(?:библиотек[а-я]*|возврат книг[а-я]*|несвоевременн[а-я]* возврат книг[а-я]*)",
    r"(?:светофор[а-я]*|проезд на красный|красный сигнал|гибдд|коап)",
    r"(?:опоздани[а-я]* на работу|прогул[а-я]*|дисциплинарн[а-я]* проступ[а-я]*)",
]


def is_informative_chunk(item: Dict[str, Any]) -> bool:
    """
    Проверяет, содержит ли фрагмент содержательную правовую норму.
    Отсеивает технические сноски, заголовки и обрывки вроде «права», «вред».
    """
    text = (item.get("text") or "").strip()
    if not text:
        return False
    if re.match(r"^\s*\((?:часть|пункт|статья)?\s*утратил[ао]?\s+силу", text, re.I):
        return False
    if re.match(r"^\s*\(наименование\s+в\s+редакции", text, re.I):
        return False
    if re.match(r"^\s*(?:Глава|ГЛАВА)\s+\d+", text):
        return False

    words = re.findall(r"[А-Яа-яЁё]{2,}", text)
    if len(words) < 3 and len(text) < 45:
        return False
    # Короткий обрывок без глагольной/нормативной лексики — не норма.
    if len(words) < 5 and not re.search(
        r"\b(?:наказ|штраф|лишен|обязан|вправе|призна|возмещ|срок|запрещ|влеч|ответствен)",
        text,
        re.I,
    ):
        return False
    return True


def is_out_of_jurisdiction(query: str) -> bool:
    """Определяет, выходит ли запрос заведомо за рамки компетенции ГК РФ и УК РФ."""
    q_lower = query.lower()
    for pat in OUT_OF_DOMAIN_PATTERNS:
        if re.search(pat, q_lower):
            return True
    return False


def expand_legal_query(query: str) -> str:
    """Нормализует сленг и разговорные термины в официальную юридическую терминологию."""
    expanded_parts = [query]
    q_lower = query.lower()
    for pattern, legal_terms in LEGAL_SYNONYM_PATTERNS:
        if re.search(pattern, q_lower):
            expanded_parts.append(legal_terms)
    return " ".join(expanded_parts)


def tokenize_legal_text(text: str) -> List[str]:
    """Токенизация текста для BM25 с поддержкой морфологического стемминга кириллицы (Snowball) и сохранением номеров статей."""
    raw_tokens = re.findall(r"\b\d+(?:\.\d+)?\b|[a-zA-Zа-яА-ЯёЁ]+", text.lower())
    result = []
    for t in raw_tokens:
        if len(t) <= 1 and not t.isdigit():
            continue
        if re.match(r"^\d+(?:\.\d+)?$", t):
            result.append(t)
        else:
            result.append(_stemmer.stem(t))
    return result


class LegalRetriever:
    """
    Модуль поиска (Retrieval) с поддержкой двух режимов:
    1. 'dense': Чистый плотный поиск SBERT (ручной baseline).
    2. 'hybrid': Оптимизированный гибридный поиск BM25 + Dense SBERT с Reciprocal Rank Fusion (RRF).
    """
    def __init__(
        self,
        model_name: str = "cointegrated/rubert-tiny2",
        index_dir: str = "data/processed/faiss_index",
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.index_dir = Path(index_dir)
        self.device = device or ("cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
        
        logger.info(f"Загрузка SBERT модели: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        self.model.max_seq_length = 512
        
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []
        self.title_idf: Dict[str, float] = {}

        # Автоматическая загрузка существующего индекса
        if (self.index_dir / "index.faiss").exists() and (self.index_dir / "metadata.json").exists():
            self.load_index()

    def _compute_title_idf(self) -> None:
        """IDF по заголовкам статей: редкие термины важнее общих слов вроде «гражданское»."""
        df: Counter = Counter()
        for item in self.metadata:
            for stem in set(tokenize_legal_text(item.get("article_title", ""))):
                df[stem] += 1
        total = max(len(self.metadata), 1)
        self.title_idf = {
            stem: math.log((total + 1) / (count + 1)) + 1.0
            for stem, count in df.items()
        }

    def _weighted_query_tokens(self, query: str) -> List[str]:
        """
        Повторяет редкие термины запроса, чтобы общие слова («гражданское законодательство»)
        не перебивали конкретный предмет («сделка»).
        """
        tokens = tokenize_legal_text(query)
        if not tokens:
            return tokens
        weighted: List[str] = []
        for token in tokens:
            idf = 0.0
            if self.bm25 is not None and hasattr(self.bm25, "idf"):
                idf = float(self.bm25.idf.get(token, 0.0))
            reps = 1
            if idf >= 3.0:
                reps = 3
            elif idf >= 1.5:
                reps = 2
            weighted.extend([token] * reps)
        return weighted

    def _title_boost(self, query_stems: set, item: Dict[str, Any]) -> float:
        """Мягкий буст за совпадение с заголовком статьи, взвешенный по редкости термина."""
        if not query_stems or not self.title_idf:
            return 1.0
        title_stems = set(tokenize_legal_text(item.get("article_title", "")))
        matched = query_stems & title_stems
        if not matched:
            return 1.0
        weight = sum(self.title_idf.get(stem, 1.0) for stem in matched)
        # Ограниченный множитель: максимум примерно +60%.
        return 1.0 + 0.6 * weight / (weight + 6.0)

    def _body_boost(self, query_stems: set, item: Dict[str, Any]) -> float:
        """
        Буст за смысловое пересечение с текстом нормы, взвешенный по IDF.
        Помогает выбрать общую норму (ст. 1064) вместо специальной (ст. 1076),
        если в вопросе нет условий специальной нормы.
        """
        if not query_stems or self.bm25 is None or not hasattr(self.bm25, "idf"):
            return 1.0

        def idf_of(stem: str) -> float:
            return max(float(self.bm25.idf.get(stem, 0.0)), 0.1)

        body_stems = set(tokenize_legal_text(item.get("text", "")[:1200]))
        matched = query_stems & body_stems
        query_weight = sum(idf_of(stem) for stem in query_stems)
        if query_weight <= 0:
            return 1.0
        ratio = sum(idf_of(stem) for stem in matched) / query_weight
        # Ограниченный множитель: максимум примерно +80%.
        return 1.0 + 0.8 * min(ratio, 1.0)

    def build_index(self, corpus_path: str = "data/processed/legal_corpus.jsonl", batch_size: int = 64) -> None:
        """Построение и сохранение векторного индекса FAISS и BM25 индекса."""
        corpus_file = Path(corpus_path)
        if not corpus_file.exists():
            raise FileNotFoundError(f"Файл корпуса не найден: {corpus_file}. Сначала запустите src.data_prep.")
            
        logger.info(f"Чтение корпуса из {corpus_file}...")
        self.metadata = []
        texts_to_embed = []
        self.tokenized_corpus = []
        
        with open(corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                self.metadata.append(item)
                truncated_text = item["text"][:1200]
                search_text = f"{item['code']} {item['chapter']} Статья {item['article_num']} {item.get('article_title', '')}. {truncated_text}"
                texts_to_embed.append(search_text)
                self.tokenized_corpus.append(tokenize_legal_text(search_text))
                
        # 1. Построение плотного индекса SBERT
        logger.info(f"Построение эмбеддингов для {len(texts_to_embed)} фрагментов (batch_size={batch_size})...")
        embeddings = self.model.encode(
            texts_to_embed,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        embeddings = np.array(embeddings, dtype=np.float32)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        
        # 2. Построение лексического индекса BM25
        logger.info(f"Построение индекса BM25Okapi по {len(self.tokenized_corpus)} документам...")
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self._compute_title_idf()
        
        self.save_index()
        logger.info(f"Индексы успешно построены: FAISS ({self.index.ntotal} векторов) + BM25Okapi.")

    def save_index(self) -> None:
        """Сохраняет FAISS индекс, BM25 модель и метаданные на диск."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "metadata.json"
        bm25_path = self.index_dir / "bm25.pkl"
        
        faiss.write_index(self.index, str(faiss_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        with open(bm25_path, "wb") as f:
            pickle.dump(self.bm25, f)
        logger.info(f"Индексы сохранены в {self.index_dir}")

    def rebuild_bm25_index(self) -> None:
        """Перестроение и сохранение индекса BM25 с актуальным стеммингом."""
        logger.info(f"Перестроение индекса BM25Okapi по {len(self.metadata)} документам корпуса...")
        corpus_tokens = [
            tokenize_legal_text(f"{c['code']} {c['chapter']} Статья {c['article_num']} {c.get('article_title', '')}. {c['text'][:1200]}")
            for c in self.metadata
        ]
        self.bm25 = BM25Okapi(corpus_tokens)
        self._compute_title_idf()
        bm25_path = self.index_dir / "bm25.pkl"
        with open(bm25_path, "wb") as f:
            pickle.dump(self.bm25, f)
        logger.info(f"Обновленный BM25 индекс сохранен в {bm25_path}")

    def load_index(self, force_rebuild_bm25: bool = False) -> None:
        """Загружает сохраненные индексы и метаданные с диска."""
        faiss_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "metadata.json"
        bm25_path = self.index_dir / "bm25.pkl"
        
        logger.info(f"Загрузка FAISS индекса из {faiss_path}...")
        self.index = faiss.read_index(str(faiss_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
            
        if bm25_path.exists() and not force_rebuild_bm25:
            logger.info(f"Загрузка BM25 индекса из {bm25_path}...")
            with open(bm25_path, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            self.rebuild_bm25_index()

        self._compute_title_idf()
        logger.info(f"Индексы загружены ({self.index.ntotal} записей).")

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        filter_code: Optional[str] = None,
        mode: str = "hybrid",
        alpha: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Универсальный метод поиска с поддержкой режимов 'dense' и 'hybrid'.
        
        Args:
            query: Запрос пользователя.
            top_k: Количество результатов.
            filter_code: Опциональный фильтр ('ГК РФ' или 'УК РФ').
            mode: 'dense' (чистый SBERT) или 'hybrid' (BM25 + SBERT с RRF).
            alpha: Вес плотного поиска (от 0.0 до 1.0) для RRF.
        """
        expanded_query = expand_legal_query(query)
        if expanded_query != query:
            logger.info(f"Запрос дополнен юридическими терминами: '{expanded_query}'")

        if mode == "dense":
            return self._retrieve_dense(expanded_query, top_k, filter_code)
        else:
            return self._retrieve_hybrid(expanded_query, top_k, filter_code, alpha)

    def _retrieve_dense(
        self,
        query: str,
        top_k: int = 3,
        filter_code: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Базовый плотный поиск (Dense SBERT)."""
        if self.index is None:
            raise RuntimeError("Векторный индекс не инициализирован.")
            
        q_emb = self.model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype=np.float32)
        
        k_search = min(top_k * 5 if filter_code else top_k, self.index.ntotal)
        scores, indices = self.index.search(q_emb, k_search)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            item["retrieval_mode"] = "dense"
            
            if filter_code and item["code"] != filter_code:
                continue
            if not is_informative_chunk(item):
                continue
                
            results.append(item)
            if len(results) >= top_k:
                break
                
        return results

    def _retrieve_hybrid(
        self,
        query: str,
        top_k: int = 3,
        filter_code: Optional[str] = None,
        alpha: float = 0.5,
        candidate_pool: int = 150
    ) -> List[Dict[str, Any]]:
        """
        Оптимизированный гибридный поиск BM25 + Dense SBERT
        с алгоритмом Reciprocal Rank Fusion (RRF).
        RRF(d) = alpha / (60 + rank_dense) + (1 - alpha) / (60 + rank_bm25)
        """
        if self.index is None or self.bm25 is None:
            raise RuntimeError("Индексы FAISS или BM25 не инициализированы.")

        # 1. Топ кандидатов Dense SBERT
        pool_size = max(candidate_pool, top_k * 40 if filter_code else top_k * 15)
        pool_size = min(pool_size, self.index.ntotal)
        q_emb = self.model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype=np.float32)
        d_scores, d_indices = self.index.search(q_emb, pool_size)

        dense_ranks = {}
        dense_scores = {}
        for rank, (score, idx) in enumerate(zip(d_scores[0], d_indices[0]), start=1):
            if idx >= 0:
                dense_ranks[idx] = rank
                dense_scores[idx] = float(score)

        # 2. Топ кандидатов BM25. Редкие термины запроса повторяются,
        # чтобы общие слова не перебивали предмет вопроса.
        q_tokens = self._weighted_query_tokens(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:pool_size]

        bm25_ranks = {}
        for rank, idx in enumerate(bm25_top_indices, start=1):
            if bm25_scores[idx] > 0.0:
                bm25_ranks[idx] = rank

        # 3. Объединение по формуле RRF
        all_candidates = set(dense_ranks.keys()).union(set(bm25_ranks.keys()))
        scored_candidates = []

        # Целевые статьи, явно указанные в запросе или полученные при синонимическом расширении
        target_articles = set(re.findall(r"(?:ст\.|стать[а-яё]*)\s*(\d+(?:\.\d+)?)", query, re.I))
        query_stems = set(tokenize_legal_text(query))

        # Кодекс, явно названный в вопросе, даёт мягкий приоритет, но не отсекает
        # вторую отрасль: пограничные вопросы («долг или мошенничество?») требуют обеих.
        preferred_code = None
        if re.search(r"\bУК\b", query, re.I):
            preferred_code = "УК РФ"
        elif re.search(r"\bГК\b", query, re.I):
            preferred_code = "ГК РФ"

        # Если кодекс указан вместе с номером статьи («ст. 158 УК РФ»),
        # это жёсткое ограничение: статья 158 ГК РФ здесь не источник.
        # Но синонимическое расширение может добавить статьи обоих кодексов —
        # тогда жёсткий фильтр отключён, иначе пограничный вопрос теряет вторую отрасль.
        explicit_code = None
        explicit_refs = set(
            re.findall(
                r"(?:стать[а-яё]*|ст\.?)\s*\d+(?:\.\d+)?\s*(УК|ГК)\b"
                r"|\b(УК|ГК)\s*(?:РФ)?\s*(?:стать[а-яё]*|ст\.?)\s*\d+",
                query,
                re.I,
            )
        )
        explicit_codes = {code.upper() for pair in explicit_refs for code in pair if code}
        if explicit_codes == {"УК"}:
            explicit_code = "УК РФ"
        elif explicit_codes == {"ГК"}:
            explicit_code = "ГК РФ"

        # Вопросы вида «что признается X / что понимается под X / что такое X»
        # сильнее всего указывают на статью-определение с X в заголовке.
        definition_head = None
        definition_match = re.search(
            r"что\s+(?:такое\s+)?(?:призна[а-яё]*|понима[а-яё]*(?:\s+под)?|явля[а-яё]*|называ[а-яё]*)\s+([а-яё-]+)",
            query,
            re.I,
        )
        if definition_match:
            definition_head = _stemmer.stem(definition_match.group(1).lower())

        k_rrf = 60
        seen_keys = set()
        for idx in all_candidates:
            r_dense = dense_ranks.get(idx)
            r_bm25 = bm25_ranks.get(idx)

            score_dense = (alpha / (k_rrf + r_dense)) if r_dense else 0.0
            score_bm25 = ((1.0 - alpha) / (k_rrf + r_bm25)) if r_bm25 else 0.0
            rrf_score = score_dense + score_bm25

            item = dict(self.metadata[idx])

            if filter_code and item["code"] != filter_code:
                continue
            if explicit_code and item["code"] != explicit_code:
                continue
            if not is_informative_chunk(item):
                continue

            # Защита от дублей, оставшихся в старом корпусе.
            key = (
                item.get("code"),
                str(item.get("article_num", "")),
                str(item.get("part_num", "")),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)

            # Буст точного соответствия статьи законодательства.
            if target_articles and str(item.get("article_num")) in target_articles:
                rrf_score *= 2.5
                # Для вопроса о содержании статьи важнее часть 1 (диспозиция/определение).
                if str(item.get("part_num", "")) == "1":
                    rrf_score *= 1.8

            # Буст по заголовку статьи, взвешенный по редкости термина.
            rrf_score *= self._title_boost(query_stems, item)
            # Буст по смысловому пересечению с текстом нормы.
            rrf_score *= self._body_boost(query_stems, item)

            # Вопрос-определение («что признается сделкой») должен вести к статье,
            # в заголовке которой стоит определяемый термин («Понятие сделки»).
            # Вопрос-определение («что признается сделкой») должен вести к статье,
            # в заголовке которой стоит определяемый термин: «Понятие сделки»,
            # «Кража», «Убийство». Длинные заголовки со словом в середине
            # («Выдача лиц, совершивших преступление») буст не получают.
            if definition_head:
                title_tokens = tokenize_legal_text(item.get("article_title", ""))
                is_definition_title = bool(title_tokens) and (
                    title_tokens[0] == _stemmer.stem("понятие")
                    or len(title_tokens) == 1
                )
                if is_definition_title and definition_head in title_tokens:
                    rrf_score *= 4.0

            # Мягкий приоритет явно названного кодекса.
            if preferred_code:
                rrf_score *= 1.35 if item.get("code") == preferred_code else 0.85

            item["score"] = float(round(rrf_score * 100, 4))
            item["dense_rank"] = r_dense
            item["bm25_rank"] = r_bm25
            item["dense_score"] = round(dense_scores.get(idx, 0.0), 4)
            item["retrieval_mode"] = "hybrid_rrf"

            scored_candidates.append(item)

        # Сортировка по убыванию итогового RRF балла
        scored_candidates.sort(key=lambda x: x["score"], reverse=True)

        # Диверсификация: не отдаём три части одной статьи, если есть другие нормы.
        results: List[Dict[str, Any]] = []
        per_article: Dict[tuple, int] = {}
        overflow: List[Dict[str, Any]] = []
        for item in scored_candidates:
            article_key = (item.get("code"), str(item.get("article_num", "")))
            if per_article.get(article_key, 0) >= 2:
                overflow.append(item)
                continue
            per_article[article_key] = per_article.get(article_key, 0) + 1
            results.append(item)
            if len(results) >= top_k:
                break

        if len(results) < top_k:
            results.extend(overflow[: top_k - len(results)])

        return results[:top_k]
