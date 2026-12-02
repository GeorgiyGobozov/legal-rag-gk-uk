import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import re
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from collections import Counter

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

from src.pipeline import LegalRAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_retrieval_metrics(
    retrieved_chunks: List[Dict[str, Any]],
    target_article: Optional[str],
    target_code: Optional[str]
) -> Dict[str, float]:
    """
    Вычисляет метрики поиска: Hit@1, Hit@3, Hit@5, MRR и точность определения кодекса.
    """
    # Если это негативный кейс (отказ / вне кодекса), поиск не оценивается:
    # автоматический Hit=1 замаскировал бы реальное качество retrieval.
    if target_article is None or target_code == "Отказ":
        return {
            "hit_1": 0.0,
            "hit_3": 0.0,
            "hit_5": 0.0,
            "mrr": 0.0,
            "code_acc": 0.0
        }
        
    retrieved_articles = [str(c.get("article_num", "")).strip() for c in retrieved_chunks]
    retrieved_codes = [c.get("code", "").strip() for c in retrieved_chunks]
    
    # Hit@k
    hit_1 = 1.0 if len(retrieved_articles) > 0 and retrieved_articles[0] == target_article else 0.0
    hit_3 = 1.0 if target_article in retrieved_articles[:3] else 0.0
    hit_5 = 1.0 if target_article in retrieved_articles[:5] else 0.0
    
    # MRR (Mean Reciprocal Rank)
    mrr = 0.0
    for rank, art in enumerate(retrieved_articles, start=1):
        if art == target_article:
            mrr = 1.0 / rank
            break
            
    # Точность кодекса (соответствует ли первый найденный кодекс целевому)
    code_acc = 1.0 if len(retrieved_codes) > 0 and retrieved_codes[0] == target_code else 0.0
    
    return {
        "hit_1": hit_1,
        "hit_3": hit_3,
        "hit_5": hit_5,
        "mrr": mrr,
        "code_acc": code_acc
    }


class RussianTokenizer:
    """Токенизатор для корректного вычисления ROUGE на русском языке (поддержка кириллицы)."""
    def tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())


def compute_generation_metrics(
    generated_text: str,
    expected_keywords: List[str]
) -> Dict[str, float]:
    """
    Вычисляет метрики генерации: ROUGE, BLEU и покрытие ключевых юридических терминов.
    """
    # Покрытие ключевых терминов
    found_kw = sum(1 for kw in expected_keywords if kw.lower() in generated_text.lower())
    keyword_coverage = found_kw / len(expected_keywords) if expected_keywords else 1.0
    
    # ROUGE с поддержкой русского языка
    gold_reference = " ".join(expected_keywords)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=RussianTokenizer())
    rouge_scores = scorer.score(gold_reference, generated_text)
    
    # BLEU
    try:
        bleu = sacrebleu.sentence_bleu(generated_text, [gold_reference]).score / 100.0
    except Exception:
        bleu = 0.0
        
    return {
        "rouge1_f": rouge_scores["rouge1"].fmeasure,
        "rouge2_f": rouge_scores["rouge2"].fmeasure,
        "rougeL_f": rouge_scores["rougeL"].fmeasure,
        "bleu": bleu,
        "keyword_coverage": keyword_coverage
    }


def evaluate_benchmark(
    pipeline: LegalRAGPipeline,
    eval_dataset_path: str = "data/processed/eval_dataset.json",
    top_k: int = 5,
    max_samples: Optional[int] = None,
    mode: str = "hybrid"
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Запускает полный бенчмарк по контрольному датасету в указанном режиме поиска.
    """
    eval_file = Path(eval_dataset_path)
    if not eval_file.exists():
        raise FileNotFoundError(f"Файл {eval_file} не найден. Сначала запустите src.data_prep.")
        
    with open(eval_file, "r", encoding="utf-8") as f:
        cases = json.load(f)
        
    if max_samples:
        cases = cases[:max_samples]
        
    logger.info(f"Запуск бенчмарка по {len(cases)} сценариям (режим={mode.upper()}, top_k={top_k})...")
    
    detailed_results = []
    
    hit_1_list = []
    hit_3_list = []
    hit_5_list = []
    mrr_list = []
    code_acc_list = []
    
    rouge1_list = []
    rouge2_list = []
    rougeL_list = []
    bleu_list = []
    kw_cov_list = []
    
    faithfulness_scores = []
    verified_cases = 0
    hallucination_cases = 0
    refusal_cases = 0
    status_counts: Counter = Counter()
    answer_kind_counts: Counter = Counter()
    target_cited_list = []
    echo_list = []
    truncation_list = []
    non_negative_count = 0
    
    retrieval_times = []
    generation_times = []
    total_times = []
    tokens_per_sec_list = []
    
    for i, case in enumerate(cases, 1):
        q = case["question"]
        t_code = case.get("target_code")
        t_art = case.get("target_article")
        kw = case.get("expected_keywords", [])
        
        logger.info(f"[{i}/{len(cases)}] {case['id']}: {q[:60]}...")
        
        # Инференс пайплайна с выбранным режимом
        res = pipeline.answer_query(query=q, top_k=top_k, mode=mode)
        
        # Метрики поиска считаем по порядку, выданному ретривером,
        # а не по переупорядоченному списку источников из ответа.
        retrieval_chunks = res.get("retrieval_chunks") or res["retrieved_chunks"]
        ret_metrics = compute_retrieval_metrics(
            retrieved_chunks=retrieval_chunks,
            target_article=t_art,
            target_code=t_code
        )
        if t_art is not None:
            hit_1_list.append(ret_metrics["hit_1"])
            hit_3_list.append(ret_metrics["hit_3"])
            hit_5_list.append(ret_metrics["hit_5"])
            mrr_list.append(ret_metrics["mrr"])
            code_acc_list.append(ret_metrics["code_acc"])
        
        # Метрики генерации
        gen_metrics = compute_generation_metrics(
            generated_text=res["answer"],
            expected_keywords=kw
        )
        rouge1_list.append(gen_metrics["rouge1_f"])
        rouge2_list.append(gen_metrics["rouge2_f"])
        rougeL_list.append(gen_metrics["rougeL_f"])
        bleu_list.append(gen_metrics["bleu"])
        kw_cov_list.append(gen_metrics["keyword_coverage"])
        
        # Faithfulness
        f_info = res["faithfulness"]
        faithfulness_scores.append(f_info["faithfulness_score"])
        status_counts[f_info["status"]] += 1
        answer_kind_counts[res.get("answer_kind", "unknown")] += 1
        if f_info["status"] in {"VERIFIED", "EXTRACTIVE_GROUNDED"}:
            verified_cases += 1
        if f_info["status"] == "REFUSAL_GROUNDED":
            refusal_cases += 1
        if f_info["status"] == "HALLUCINATION_DETECTED":
            hallucination_cases += 1

        if t_art is not None:
            non_negative_count += 1
            cited = [str(a) for a in f_info.get("cited_articles", [])]
            target_cited_list.append(1.0 if str(t_art) in cited else 0.0)
            echo_list.append(1.0 if f_info.get("echo_detected") else 0.0)
            answer_text = str(res.get("answer", "")).strip()
            truncated = bool(res.get("truncated", False)) or not bool(
                re.search(r"[.!?…]\s*$", answer_text)
            )
            truncation_list.append(1.0 if truncated else 0.0)
            
        # Тайминги
        m = res["metrics"]
        retrieval_times.append(m["retrieval_time_sec"])
        generation_times.append(m["generation_time_sec"])
        total_times.append(m["total_time_sec"])
        tokens_per_sec_list.append(m["tokens_per_sec"])
        
        # Подробная запись для последующего Error Analysis
        detailed_results.append({
            "case_id": case["id"],
            "category": case.get("category", "General"),
            "question": q,
            "target_code": t_code,
            "target_article": t_art,
            "gold_citation": case.get("gold_citation"),
            "retrieved_citations": [c["full_citation"] for c in retrieval_chunks],
            "generated_answer": res["answer"],
            "answer_kind": res.get("answer_kind"),
            "primary_citation": res.get("primary_citation"),
            "truncated": res.get("truncated", False),
            "qualification_rejected": res.get("qualification_rejected", False),
            "faithfulness": f_info,
            "metrics": {
                **ret_metrics,
                **gen_metrics,
                "latency_total_sec": m["total_time_sec"]
            }
        })
        
    n = len(cases)
    summary = {
        "dataset_size": n,
        "retrieval": {
            "Hit@1": round(float(np.mean(hit_1_list)), 4),
            "Hit@3": round(float(np.mean(hit_3_list)), 4),
            "Hit@5": round(float(np.mean(hit_5_list)), 4),
            "MRR": round(float(np.mean(mrr_list)), 4),
            "Code_Accuracy": round(float(np.mean(code_acc_list)), 4)
        },
        "generation": {
            "ROUGE-1": round(float(np.mean(rouge1_list)), 4),
            "ROUGE-2": round(float(np.mean(rouge2_list)), 4),
            "ROUGE-L": round(float(np.mean(rougeL_list)), 4),
            "BLEU": round(float(np.mean(bleu_list)), 4),
            "Keyword_Coverage": round(float(np.mean(kw_cov_list)), 4),
            "answer_kind_counts": dict(answer_kind_counts)
        },
        "faithfulness": {
            "mean_faithfulness_score": round(float(np.mean(faithfulness_scores)), 4),
            "verified_rate": round(verified_cases / n, 4),
            "extractive_grounded_rate": round(
                status_counts.get("EXTRACTIVE_GROUNDED", 0) / n, 4
            ),
            "refusal_rate": round(refusal_cases / n, 4),
            "hallucination_rate": round(hallucination_cases / n, 4),
            "partially_verified_rate": round(
                status_counts.get("PARTIALLY_VERIFIED", 0) / n, 4
            ),
            "target_cited_rate": round(
                float(np.mean(target_cited_list)) if target_cited_list else 0.0, 4
            ),
            "echo_rate": round(float(np.mean(echo_list)) if echo_list else 0.0, 4),
            "truncation_rate": round(
                float(np.mean(truncation_list)) if truncation_list else 0.0, 4
            ),
            "negative_cases": n - non_negative_count,
            "status_counts": dict(status_counts)
        },
        "latency_and_throughput": {
            "mean_retrieval_sec": round(float(np.mean(retrieval_times)), 4),
            "mean_generation_sec": round(float(np.mean(generation_times)), 4),
            "mean_total_latency_sec": round(float(np.mean(total_times)), 4),
            "mean_tokens_per_sec": round(float(np.mean(tokens_per_sec_list)), 2)
        }
    }
    
    return summary, detailed_results


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк оценки качества (Этап 4 / 5): Retrieval + Generation + Faithfulness")
    parser.add_argument("--config", default="configs/config.yaml", help="Путь к конфигу")
    parser.add_argument("--eval-file", default="data/processed/eval_dataset.json", help="Путь к датасету")
    parser.add_argument("--output-dir", default="reports/metrics", help="Папка для сохранения метрик")
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense"], help="Режим поиска: hybrid или dense")
    parser.add_argument("--name", default=None, help="Имя префикса выходных файлов (по умолчанию: optimized или baseline)")
    parser.add_argument("--max-samples", type=int, default=None, help="Лимит запросов (для быстрого прогона)")
    args = parser.parse_args()
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    file_prefix = args.name if args.name else ("optimized" if args.mode == "hybrid" else "baseline")
    
    pipeline = LegalRAGPipeline(config_path=args.config)
    summary, detailed = evaluate_benchmark(
        pipeline=pipeline,
        eval_dataset_path=args.eval_file,
        top_k=5,
        max_samples=args.max_samples,
        mode=args.mode
    )
    
    # Сохраняем сводные и детализированные метрики
    summary_path = out_dir / f"{file_prefix}_metrics.json"
    detailed_path = out_dir / f"{file_prefix}_detailed.json"
    
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, ensure_ascii=False, indent=2)
        
    print("\n" + "=" * 65)
    print(f"      ИТОГОВЫЙ СВОДНЫЙ ОТЧЕТ ПО МЕТРИКАМ ({file_prefix.upper()} RAG, РЕЖИМ {args.mode.upper()})")
    print("=" * 65)
    print(f"Размер контрольной выборки: {summary['dataset_size']} сценариев\n")
    
    def _print_metrics(block: str, values: dict, label_width: int) -> None:
        print(f"{block}:")
        for k, v in values.items():
            if isinstance(v, float):
                print(f"  {k:{label_width}}: {v:.4f}")
            elif isinstance(v, (int, str)):
                print(f"  {k:{label_width}}: {v}")
            else:
                print(f"  {k:{label_width}}: {v}")

    _print_metrics(f"[RETRIEVAL МЕТРИКИ ({args.mode.upper()})]", summary["retrieval"], 15)
    _print_metrics("\n[GENERATION МЕТРИКИ (Qwen2.5-0.5B)]", summary["generation"], 15)
    _print_metrics("\n[FAITHFULNESS И ФАКТИЧЕСКАЯ ТОЧНОСТЬ]", summary["faithfulness"], 25)
    _print_metrics("\n[ПРОИЗВОДИТЕЛЬНОСТЬ И СКОРОСТЬ]", summary["latency_and_throughput"], 25)
        
    print("=" * 65)
    print(f"Результаты успешно сохранены в:\n  {summary_path}\n  {detailed_path}\n")


if __name__ == "__main__":
    main()
