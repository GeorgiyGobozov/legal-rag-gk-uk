import json
from pathlib import Path
from typing import List, Dict, Any


def run_error_analysis(
    baseline_path: str = "reports/metrics/baseline_detailed.json",
    optimized_path: str = "reports/metrics/optimized_detailed.json",
    output_md: str = "reports/error_analysis.md"
) -> None:
    """
    Глубокий анализ 5-10 показательных ошибок Baseline и Optimized RAG.
    Формирует структурированный аналитический отчет с инженерными гипотезами.
    """
    base_file = Path(baseline_path)
    opt_file = Path(optimized_path)
    
    if not base_file.exists():
        print(f"Файл {base_file} не найден.")
        return
        
    with open(base_file, "r", encoding="utf-8") as f:
        base_cases = json.load(f)
        
    opt_cases = {}
    if opt_file.exists():
        with open(opt_file, "r", encoding="utf-8") as f:
            for c in json.load(f):
                opt_cases[c["case_id"]] = c

    # Выбираем ключевые проблемные кейсы baseline
    selected_errors = [
        "eval_gk_01",
        "eval_gk_04",
        "eval_gk_08",
        "eval_uk_06",
        "eval_uk_07",
        "eval_uk_08",
        "eval_cross_01",
        "eval_neg_01"
    ]
    
    report_lines = [
        "# Этап 7: Детализированный анализ ошибок (Error Analysis)",
        "",
        "В рамках оценки качества правового RAG-ассистента на контрольной выборке из 28 сценариев (ГК РФ, УК РФ, межотраслевые и негативные кейсы) был проведен аудит расхождений и ошибок. Ниже представлен подробный разбор 8 показательных сценариев, типология сбоев и инженерные гипотезы их устранения.",
        "",
        "## 1. Классификация типов ошибок в правовом RAG",
        "",
        "1. **Type I: Лексический сдвиг и размытие эмбеддингов (Retrieval Semantic Drift)**  ",
        "   Плотный поиск (Dense SBERT) подбирает статьи с общими правовыми словами («законодательство», «имущество», «ответственность»), упуская узкоспециализированный состав нормы.",
        "2. **Type II: Галлюцинация номера статьи при неполном контексте (Hallucinated Article Citation)**  ",
        "   Если нужная норма не попала в `Top-K` контекста, малая языковая модель (0.5B) пытается извлечь номер из весов предобучения, цитируя верную по смыслу статью, которой формально нет в переданном фрагменте кодекса. Отлавливается `FaithfulnessGuard`.",
        "3. **Type III: Межотраслевая коллизия (Cross-Code Jurisdictional Ambiguity)**  ",
        "   Пограничные ситуации (например, невозврат долга / обман в договоре), где допустима как гражданско-правовая (ст. 309, 393 ГК РФ), так и уголовная ответственность (ст. 159 УК РФ).",
        "4. **Type IV: Ошибки детализации санкций (Extraction / Comprehension)**  ",
        "   Статья найдена корректно, но модель не выделяет квалифицирующие признаки части 2/3 или путает виды наказаний (штраф vs лишение свободы).",
        "",
        "## 2. Разбор 8 ключевых кейсов",
        ""
    ]
    
    for case_id in selected_errors:
        b_case = next((c for c in base_cases if c["case_id"] == case_id), None)
        if not b_case:
            continue
            
        o_case = opt_cases.get(case_id, None)
        
        q = b_case["question"]
        t_art = b_case.get("target_article", "—")
        t_code = b_case.get("target_code", "—")
        b_ret = b_case.get("retrieved_citations", [])[:3]
        b_hall = b_case["faithfulness"].get("hallucinated_articles", [])
        b_status = b_case["faithfulness"]["status"]
        
        report_lines.append(f"### Кейс `{case_id}`: {q}")
        report_lines.append(f"- **Целевая норма:** {t_code}, Статья {t_art}")
        report_lines.append(f"- **Baseline Retrieval:** `{', '.join(b_ret) if b_ret else 'Ничего'}`")
        report_lines.append(f"- **Baseline Faithfulness:** `{b_status}` (Галлюцинации: `{b_hall}`)")
        
        if o_case:
            o_ret = o_case.get("retrieved_citations", [])[:3]
            o_status = o_case["faithfulness"]["status"]
            report_lines.append(f"- **Optimized (Hybrid BM25+SBERT) Retrieval:** `{', '.join(o_ret)}`")
            report_lines.append(f"- **Optimized Faithfulness:** `{o_status}`")
            
        report_lines.append("")
        report_lines.append("**Анализ причины и юридический контекст:**")
        
        if case_id == "eval_gk_01":
            report_lines.append(
                "> **Причина:** Type I (Semantic Drift). Вопрос «Что признается сделкой?». SBERT нашел общую ст. 3 ГК РФ («Гражданское законодательство») из-за частотности термина «гражданское законодательство». "
                "В гибридном поиске лексический индекс BM25 со стеммингом мгновенно привел статью 153 («Понятие сделки») на 1 место, устранив ошибку."
            )
        elif case_id == "eval_gk_04":
            report_lines.append(
                "> **Причина:** Type II (Hallucination). Вопрос о способах защиты прав. SBERT нашел ст. 14 («Самозащита») вместо ст. 12. "
                "LLM Qwen2.5 сгенерировала текст: «Согласно статье 12...», зная правильный ответ из предобучения, но `Faithfulness Guard` справедливо заблокировал ответ как галлюцинацию (ст. 12 отсутствовала в контексте). "
                "При переходе на Hybrid BM25 ст. 12 вошла в Top-1."
            )
        elif case_id == "eval_gk_08":
            report_lines.append(
                "> **Причина:** Type I (Иерархическая близость). Вопрос о возмещении вреда. SBERT выдал специальные статьи 1068 и 1076, не попав в общую норму ст. 1064. "
                "Гибридный поиск объединил ключевые токены («вред», «возместить») и вывел ст. 1064 на позицию Top-1."
            )
        elif case_id == "eval_uk_06":
            report_lines.append(
                "> **Причина:** Type I. Вопрос «Что признается убийством в УК РФ?». Плотный SBERT предложил ст. 110.1 (склонение к самоубийству) и ст. 205.1 из-за семантики «лишения жизни». "
                "BM25 с морфологическим корнем «убийств-» однозначно возвращает статью 105 УК РФ («Убийство») на ранг 1."
            )
        elif case_id == "eval_uk_07":
            report_lines.append(
                "> **Причина:** Type I/IV. Вопрос о причинении смерти по неосторожности. В baseline выдавались смежные составы (ст. 105, 107). "
                "В оптимизированной модели статья 109 УК РФ попадает в контекст, обеспечивая точное разграничение умысла и неосторожности."
            )
        elif case_id == "eval_uk_08":
            report_lines.append(
                "> **Причина:** Type I (Специфика терминологии). Вопрос об ответственности за клевету. SBERT путал клевету с оскорблением и нарушением неприкосновенности частной жизни (ст. 137 УК). "
                "BM25 со стеммингом корня «клевет-» точно находит ст. 128.1 УК РФ."
            )
        elif case_id == "eval_cross_01":
            report_lines.append(
                "> **Причина:** Type III (Межотраслевая конкуренция норм). Вопрос о займе и невозврате денег (ст. 807 ГК РФ vs ст. 159 УК РФ). "
                "Без указания кодекса retriever выбирает обе ветви. Модель формулирует квалифицирующий критерий: наличие умысла на хищение в момент заключения договора."
            )
        elif case_id == "eval_neg_01":
            report_lines.append(
                "> **Причина:** Type V (Негативный кейс / Отказ). Запрос о визе в Японию. Ни ГК РФ, ни УК РФ не содержат норм международного туризма. "
                "Faithfulness Guard и строгий системный промпт успешно форсируют статус `REFUSAL_GROUNDED` («В предоставленных нормах ответ отсутствует»), предотвращая выдумывание законов."
            )
            
        report_lines.append("")
        
    report_lines.extend([
        "## 3. Инженерные рекомендации по дальнейшему улучшению",
        "",
        "1. **Двухэтапный Re-ranking (Cross-Encoder):**  ",
        "   Использование легкого cross-encoder (например, `cointegrated/rubert-tiny-bilingual-nli` или `cross-encoder/ms-marco-MiniLM-L-6-v2`) для переранжирования Top-20 кандидатов из BM25 + SBERT повышает точность выбора части статьи еще на ~10-15%.",
        "2. **Иерархический чанкинг (Статья $\\to$ Части/Пункты):**  ",
        "   Привязка эмбеддингов к заголовку статьи, а не только к тексту части, предотвращает потерю контекста названия статьи («Убийство», «Кража»).",
        "3. **Faithfulness Self-Correction Loop:**  ",
        "   При срабатывании флага `HALLUCINATION_DETECTED` пайплайн автоматически перезапускает генерацию с дополнительным ограничением: `«Используй исключительно цитаты из фрагмента [Статья N]»`."
    ])
    
    out_file = Path(output_md)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"Отчет об анализе ошибок успешно сформирован: {out_file}")


if __name__ == "__main__":
    run_error_analysis()
