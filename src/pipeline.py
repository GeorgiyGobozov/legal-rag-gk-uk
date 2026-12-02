import time
import logging
import argparse
from typing import Dict, Any, Optional

import numpy as np
import torch
import yaml

from src.retriever import LegalRetriever, is_out_of_jurisdiction
from src.generator import LegalGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LegalRAGPipeline:
    """
    Единый RAG-конвейер для правового консультирования по ГК РФ и УК РФ:
    SBERT Retrieval (FAISS) + Qwen2.5-0.5B Generation + Faithfulness Guard.
    """
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        
        # Инициализация поискового модуля
        retriever_cfg = self.config["models"]["retriever"]
        self.retriever = LegalRetriever(
            model_name=retriever_cfg["name"],
            index_dir=self.config["paths"]["faiss_index_dir"]
        )
        
        # Если индекс еще не построен, строим его
        if self.retriever.index is None:
            logger.info("Индекс не найден. Выполняется автоматическая индексация корпуса...")
            self.retriever.build_index(corpus_path=self.config["paths"]["corpus_file"])
            
        # Инициализация генератора
        gen_cfg = self.config["models"]["generator"]
        self.generator = LegalGenerator(
            model_name=gen_cfg["name"],
            torch_dtype=torch.float16 if gen_cfg.get("torch_dtype") == "float16" else torch.float32
        )
        
        self.default_top_k = retriever_cfg.get("top_k", 3)

    def _load_config(self) -> Dict[str, Any]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _dedupe_chunks(chunks: list) -> list:
        """
        Убирает повторы одного и того же фрагмента в выдаче.
        Если под одной ссылкой пришли разные тексты, оставляет самый полный.
        """
        best_by_citation = {}
        for chunk in chunks:
            key = chunk.get("full_citation") or (
                chunk.get("code"),
                chunk.get("article_num"),
                chunk.get("part_num"),
            )
            current = best_by_citation.get(key)
            if current is None or len(str(chunk.get("text", ""))) > len(str(current.get("text", ""))):
                best_by_citation[key] = chunk

        return sorted(
            best_by_citation.values(),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

    def answer_query(
        self,
        query: str,
        filter_code: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        answer_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Полный цикл обработки запроса: поиск (hybrid или dense) + генерация + верификация.
        """
        k = top_k or self.default_top_k
        t_start = time.time()

        # 1. Проверка юрисдикции выполняется до поиска: не тратим время и не показываем
        # пользователю случайные нормы по вопросу вне предмета ГК РФ / УК РФ.
        if is_out_of_jurisdiction(query):
            refusal_answer = (
                "В предоставленных нормах законодательства РФ (ГК РФ и УК РФ) ответ на данный вопрос отсутствует.\n\n"
                "Данный запрос не относится к предмету правового регулирования Гражданского или Уголовного кодекса Российской Федерации."
            )
            total_time = round(time.time() - t_start, 3)
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
            return {
                "query": query,
                "filter_code": filter_code,
                "answer": refusal_answer,
                "answer_kind": "refusal",
                "final_answer": refusal_answer,
                "truncated": False,
                "retrieved_chunks": [],
                "faithfulness": {
                    "faithfulness_score": 1.0,
                    "status": "REFUSAL_GROUNDED",
                    "cited_articles": [],
                    "verified_articles": [],
                    "hallucinated_articles": [],
                    "context_articles": [],
                    "support_score": 0.0,
                    "echo_detected": False,
                    "unsupported_numbers": [],
                    "unsupported_sanctions": []
                },
                "metrics": {
                    "retrieval_time_sec": 0.0,
                    "generation_time_sec": 0.0,
                    "total_time_sec": total_time,
                    "generated_tokens": 0,
                    "tokens_per_sec": 0.0,
                    "vram_allocated_mb": vram_mb
                }
            }

        # 2. Этап Retrieval. Расширение сленга выполняет сам ретривер,
        # повторно подмешивать его в вопрос генератору не нужно.
        t_ret_0 = time.time()
        retrieved_chunks = self.retriever.retrieve(
            query,
            top_k=k,
            filter_code=filter_code,
            mode=mode,
            alpha=self.config["models"]["retriever"].get("hybrid_alpha", 0.5)
        )
        retrieved_chunks = self._dedupe_chunks(retrieved_chunks)
        retrieval_time = time.time() - t_ret_0

        # 3. Этап Generation & Faithfulness
        # answer_mode можно передать per-request; иначе берём из конфига.
        # "grounded" — без LLM (только экстрактивный + Итоговый ответ);
        # "hybrid"/"llm" — подключить генерацию Qwen под FaithfulnessGuard.
        answer_mode = answer_mode or self.config["models"]["generator"].get("answer_mode", "hybrid")
        answer, gen_stats = self.generator.generate(
            query=query,
            context_chunks=retrieved_chunks,
            max_new_tokens=self.config["models"]["generator"].get("max_new_tokens", 256),
            temperature=self.config["models"]["generator"].get("temperature", 0.1),
            answer_mode=answer_mode,
        )
        total_time = time.time() - t_start

        # Исходный порядок ретривера сохраняем отдельно: метрики поиска должны
        # считаться по нём, а не по переупорядоченному списку источников.
        retrieval_chunks = list(retrieved_chunks)

        # Основная норма, на которой построен ответ, должна идти первой в списке источников.
        primary_citation = gen_stats.get("primary_citation")
        if primary_citation:
            retrieved_chunks = sorted(
                retrieved_chunks,
                key=lambda item: 0 if item.get("full_citation") == primary_citation else 1,
            )
        
        # Замер пиковой VRAM памяти во время генерации (веса + KV-кэш + активации)
        vram_mb = gen_stats.get("vram_allocated_mb", 0.0)
        if vram_mb == 0.0 and torch.cuda.is_available():
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            
        return {
            "query": query,
            "filter_code": filter_code,
            "answer": answer,
            "answer_kind": gen_stats.get("answer_kind", "extractive"),
            "final_answer": gen_stats.get("final_answer", ""),
            "generated_answer": gen_stats.get("generated_answer"),
            "generated_answer_supported": gen_stats.get("generated_answer_supported"),
            "generated_answer_warning": gen_stats.get("generated_answer_warning"),
            "generated_answer_explanation": gen_stats.get("generated_answer_explanation"),
            "truncated": bool(gen_stats.get("truncated", False)),
            "primary_citation": gen_stats.get("primary_citation"),
            "qualification_rejected": bool(gen_stats.get("qualification_rejected", False)),
            "retrieved_chunks": retrieved_chunks,
            "retrieval_chunks": retrieval_chunks,
            "faithfulness": gen_stats["faithfulness"],
            "metrics": {
                "retrieval_time_sec": round(retrieval_time, 3),
                "generation_time_sec": gen_stats["generation_time_sec"],
                "total_time_sec": round(total_time, 3),
                "generated_tokens": gen_stats["generated_tokens"],
                "tokens_per_sec": gen_stats["tokens_per_sec"],
                "vram_allocated_mb": vram_mb
            }
        }


def main():
    parser = argparse.ArgumentParser(description="Запуск базового RAG-конвейера (SBERT + Qwen2.5-0.5B)")
    parser.add_argument("--query", type=str, default="Какая ответственность предусмотрена за кражу чужого имущества?", help="Вопрос пользователя")
    parser.add_argument("--code", type=str, default=None, choices=["ГК РФ", "УК РФ"], help="Фильтр по кодексу")
    parser.add_argument("--top-k", type=int, default=3, help="Количество норм для контекста")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "dense"], help="Режим поиска: hybrid (BM25+SBERT) или dense (SBERT)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Путь к файлу конфигурации")
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print(f" ИНИЦИАЛИЗАЦИЯ ЮРИДИЧЕСКОГО RAG-АССИСТЕНТА (РЕЖИМ: {args.mode.upper()})")
    print("=" * 60)
    
    pipeline = LegalRAGPipeline(config_path=args.config)
    result = pipeline.answer_query(query=args.query, filter_code=args.code, top_k=args.top_k, mode=args.mode)
    
    print("\n[ВОПРОС]:", result["query"])
    print("\n[НАЙДЕННЫЙ ПРАВОВОЙ КОНТЕКСТ]:")
    for i, c in enumerate(result["retrieved_chunks"], 1):
        print(f"  {i}. {c['full_citation']} (сходство: {c['score']:.3f})")
        print(f"     {c['text'][:140]}...")
        
    print("\n[ОТВЕТ АССИСТЕНТА]:")
    print(result["answer"])
    
    print("\n[КОНТРОЛЬ FAITHFULNESS]:")
    f_info = result["faithfulness"]
    print(f"  Статус: {f_info['status']} | Оценка верности: {f_info['faithfulness_score']}")
    print(f"  Цитируемые статьи: {f_info['cited_articles']}")
    print(f"  Подтвержденные статьи: {f_info['verified_articles']}")
    if f_info["hallucinated_articles"]:
        print(f"  ВНИМАНИЕ! Галлюцинации (вне контекста): {f_info['hallucinated_articles']}")
        
    print("\n[ПРОИЗВОДИТЕЛЬНОСТЬ]:")
    m = result["metrics"]
    print(f"  Поиск: {m['retrieval_time_sec']} с | Генерация: {m['generation_time_sec']} с | Всего: {m['total_time_sec']} с")
    print(f"  Скорость генерации: {m['tokens_per_sec']} токенов/с | Память VRAM: {m['vram_allocated_mb']} МБ")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
