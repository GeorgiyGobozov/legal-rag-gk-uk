import pytest
from src.generator import LegalGenerator


def test_verify_faithfulness_verified():
    # Создаем фиктивный генератор без загрузки весов модели только для проверки логики гарда
    context_chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "text": "Кража, то есть тайное хищение чужого имущества, наказывается штрафом.",
        },
        {
            "code": "УК РФ",
            "article_num": "159",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 159, часть 1",
            "text": "Мошенничество, то есть хищение чужого имущества путем обмана.",
        },
    ]
    answer = "Согласно статье 158 УК РФ, кража наказывается штрафом."

    # Прямой вызов метода верификации
    guard_result = LegalGenerator.verify_faithfulness(None, answer, context_chunks)
    assert guard_result["status"] == "VERIFIED"
    assert guard_result["faithfulness_score"] == 1.0
    assert "158" in guard_result["verified_articles"]
    assert len(guard_result["hallucinated_articles"]) == 0


def test_verify_faithfulness_hallucination():
    context_chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158",
            "text": "Кража",
        }
    ]
    answer = "Согласно статье 105 УК РФ, за убийство предусмотрено лишение свободы."

    guard_result = LegalGenerator.verify_faithfulness(None, answer, context_chunks)
    assert guard_result["status"] == "HALLUCINATION_DETECTED"
    assert guard_result["faithfulness_score"] == 0.0
    assert "105" in guard_result["hallucinated_articles"]


def test_verify_faithfulness_refusal():
    context_chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158",
            "text": "Кража",
        }
    ]
    answer = "В предоставленных нормах ответ на данный вопрос отсутствует."

    guard_result = LegalGenerator.verify_faithfulness(None, answer, context_chunks)
    assert guard_result["status"] == "REFUSAL_GROUNDED"
    assert guard_result["faithfulness_score"] == 1.0


def test_verify_faithfulness_wrong_code():
    context_chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "text": "Кража, то есть тайное хищение чужого имущества.",
        }
    ]
    answer = "Согласно статье 158 ГК РФ, это неверная отрасль права."

    guard_result = LegalGenerator.verify_faithfulness(None, answer, context_chunks)
    assert guard_result["status"] == "HALLUCINATION_DETECTED"
    assert "158" in guard_result["hallucinated_articles"]


def test_verify_faithfulness_flags_unsupported_sanction():
    context_chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "text": "Кража, то есть тайное хищение чужого имущества.",
        }
    ]
    answer = "Согласно статье 158 УК РФ, кража наказывается штрафом."

    guard_result = LegalGenerator.verify_faithfulness(None, answer, context_chunks)
    assert guard_result["status"] == "PARTIALLY_VERIFIED"
    assert "штраф" in guard_result["unsupported_sanctions"]


def test_build_extractive_answer_gk_without_sanction():
    chunks = [
        {
            "code": "ГК РФ",
            "article_num": "153",
            "part_num": "1",
            "full_citation": "ГК РФ, Статья 153",
            "article_title": "Понятие сделки",
            "text": (
                "Сделками признаются действия граждан и юридических лиц, "
                "направленные на установление, изменение или прекращение "
                "гражданских прав и обязанностей."
            ),
            "score": 1.0,
        }
    ]

    answer, meta = LegalGenerator.build_extractive_answer("Что признается сделкой?", chunks)

    assert "1. Применимая норма: ГК РФ, Статья 153" in answer
    assert "Сделками признаются" in answer
    assert "штраф" not in answer.lower()
    assert "санкция не предусмотрена" in answer.lower()
    assert meta["truncated"] is False


def test_build_extractive_answer_uk_keeps_source_sanction():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "article_title": "Кража",
            "text": (
                "Кража, то есть тайное хищение чужого имущества, "
                "наказывается штрафом в размере до восьмидесяти тысяч рублей."
            ),
            "score": 1.0,
        }
    ]

    answer, _ = LegalGenerator.build_extractive_answer("Что понимается под кражей?", chunks)

    assert "Санкция (из текста нормы)" in answer
    assert "наказывается штрафом" in answer


def test_structured_extractive_answer_is_grounded():
    chunks = [
        {
            "code": "ГК РФ",
            "article_num": "153",
            "part_num": "1",
            "full_citation": "ГК РФ, Статья 153",
            "article_title": "Понятие сделки",
            "text": (
                "Сделками признаются действия граждан и юридических лиц, "
                "направленные на установление, изменение или прекращение "
                "гражданских прав и обязанностей."
            ),
            "score": 1.0,
        }
    ]
    answer, _ = LegalGenerator.build_extractive_answer("Что признается сделкой?", chunks)

    guard_result = LegalGenerator.verify_faithfulness(None, answer, chunks)

    assert guard_result["status"] == "EXTRACTIVE_GROUNDED"
    assert guard_result["faithfulness_score"] == 1.0


def test_structured_answer_ignores_citations_inside_quote():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "5",
            "full_citation": "УК РФ, Статья 158, часть 5",
            "article_title": "Кража",
            "text": (
                "В случае, когда предметом хищения является доход, облагаемый налогом, "
                "в размер хищения не подлежит включению сумма налога. "
                "Ссылки на другие статьи - ст.159 - ст.159.1 - ст.159.3"
            ),
            "score": 1.0,
        }
    ]

    answer, _ = LegalGenerator.build_extractive_answer("Что понимается под кражей?", chunks)
    guard_result = LegalGenerator.verify_faithfulness(None, answer, chunks)

    assert guard_result["status"] == "EXTRACTIVE_GROUNDED"
    assert guard_result["cited_articles"] == ["158"]
    assert guard_result["hallucinated_articles"] == []


def test_select_primary_chunk_prefers_part_one_for_explicit_article():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "5",
            "full_citation": "УК РФ, Статья 158, часть 5",
            "article_title": "Кража",
            "text": "В случае, когда предметом хищения является доход, облагаемый налогом. Ссылки на другие статьи - ст.159",
            "score": 3.0,
        },
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "2",
            "full_citation": "УК РФ, Статья 158, часть 2",
            "article_title": "Кража",
            "text": "Кража, совершенная группой лиц по предварительному сговору.",
            "score": 2.0,
        },
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "article_title": "Кража",
            "text": "Кража, то есть тайное хищение чужого имущества, наказывается штрафом.",
            "score": 1.0,
        },
    ]

    primary = LegalGenerator.select_primary_chunk(
        "Что понимается под кражей в статье 158 УК РФ?", chunks
    )

    assert primary["part_num"] == "1"


def test_select_primary_chunk_honors_explicit_part():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "article_title": "Кража",
            "text": "Кража, то есть тайное хищение чужого имущества.",
            "score": 1.0,
        },
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "2",
            "full_citation": "УК РФ, Статья 158, часть 2",
            "article_title": "Кража",
            "text": "Кража, совершенная группой лиц по предварительному сговору.",
            "score": 0.9,
        },
    ]

    primary = LegalGenerator.select_primary_chunk(
        "Что говорит часть 2 статьи 158 УК РФ?", chunks
    )

    assert primary["part_num"] == "2"


def test_postprocess_summary_removes_context_echo():
    context_chunks = [
        {
            "text": (
                "Сделками признаются действия граждан и юридических лиц, "
                "направленные на установление, изменение или прекращение "
                "гражданских прав и обязанностей."
            )
        }
    ]
    raw = (
        "[1] ГК РФ, Статья 153: Сделками признаются действия граждан.\n\n"
        "Квалификация: Норма определяет понятие сделки."
    )

    cleaned = LegalGenerator.postprocess_summary(raw, context_chunks)

    assert not cleaned.startswith("[1]")
    assert "Квалификация:" not in cleaned


def test_expand_legal_query_drugs():
    from src.retriever import expand_legal_query

    q = "у подсудимого нашли 8 граммов гаша на кармане"
    expanded = expand_legal_query(q)
    assert "228" in expanded
    assert "наркотическ" in expanded


def test_tokenize_legal_text_preserves_article_dots():
    from src.retriever import tokenize_legal_text

    tokens = tokenize_legal_text("Статья 228.3 УК РФ и статья 228")
    assert "228.3" in tokens
    assert "228" in tokens


DEFENSE_CHUNKS = [
    {
        "code": "УК РФ",
        "article_num": "37",
        "part_num": "1",
        "full_citation": "УК РФ, Статья 37, часть 1",
        "article_title": "Необходимая оборона",
        "text": (
            "Не является преступлением причинение вреда посягающему лицу в состоянии "
            "необходимой обороны, то есть при защите личности и прав обороняющегося или "
            "других лиц, охраняемых законом интересов общества или государства от "
            "общественно опасного посягательства, если это посягательство было сопряжено "
            "с насилием, опасным для жизни обороняющегося или другого лица, либо с "
            "непосредственной угрозой применения такого насилия."
        ),
        "score": 1.0,
    },
    {
        "code": "УК РФ",
        "article_num": "37",
        "part_num": "2",
        "full_citation": "УК РФ, Статья 37, часть 2",
        "article_title": "Необходимая оборона",
        "text": (
            "Защита от посягательства, не сопряженного с насилием, опасным для жизни "
            "обороняющегося или другого лица, либо с непосредственной угрозой применения "
            "такого насилия, является правомерной, если при этом не было допущено "
            "превышения пределов необходимой обороны, то есть умышленных действий, явно "
            "не соответствующих характеру и опасности посягательства."
        ),
        "score": 0.9,
    },
]


def test_final_answer_for_conditions_uses_all_parts_of_article():
    _, meta = LegalGenerator.build_extractive_answer(
        "При каких условиях действия лица при необходимой обороне не являются преступлением?",
        DEFENSE_CHUNKS,
    )

    final_answer = meta["final_answer"]

    assert "Условия:" in final_answer
    assert "(ч. 1)" in final_answer
    assert "(ч. 2)" in final_answer
    assert "превышения пределов" in final_answer
    # Главный регресс прошлых итераций — обрезка итогового ответа.
    assert "жизн…" not in final_answer
    assert not final_answer.rstrip().endswith(("…", "жизн"))
    assert len(final_answer) > 320


def test_final_answer_for_definition_is_short_and_direct():
    chunks = [
        {
            "code": "ГК РФ",
            "article_num": "153",
            "part_num": "1",
            "full_citation": "ГК РФ, Статья 153",
            "article_title": "Понятие сделки",
            "text": (
                "Сделками признаются действия граждан и юридических лиц, направленные "
                "на установление, изменение или прекращение гражданских прав и обязанностей."
            ),
            "score": 1.0,
        }
    ]

    _, meta = LegalGenerator.build_extractive_answer("Что признается сделкой?", chunks)

    assert meta["final_answer"].startswith("Сделками признаются")
    assert "Применимая норма" not in meta["final_answer"]


def test_final_answer_for_sanction_question_returns_sanction():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "article_title": "Кража",
            "text": "Кража, то есть тайное хищение чужого имущества, наказывается штрафом.",
            "score": 1.0,
        }
    ]

    _, meta = LegalGenerator.build_extractive_answer("Какая ответственность за кражу?", chunks)

    assert meta["final_answer"].startswith("По норме УК РФ, Статья 158, часть 1")
    assert "штрафом" in meta["final_answer"]


def test_generate_grounded_does_not_require_model():
    # __new__ даёт объект без загрузки весов: grounded-ветка не должна обращаться к модели.
    generator = LegalGenerator.__new__(LegalGenerator)

    answer, stats = generator.generate("Что признается сделкой?", DEFENSE_CHUNKS, answer_mode="grounded")

    assert stats["answer_kind"] == "extractive"
    assert stats["generated_tokens"] == 0
    assert stats["generation_time_sec"] == 0
    assert stats["generated_answer"] is None
    assert stats["final_answer"]
    assert answer


def test_summary_check_rejects_institute_from_another_norm():
    summary = (
        "Действия лица не являются преступлением, если они совершены "
        "в состоянии крайней необходимости."
    )

    supported, reason = LegalGenerator._summary_check(summary, DEFENSE_CHUNKS, DEFENSE_CHUNKS[0])

    assert supported is False
    assert "другой нормы" in reason


def test_summary_check_accepts_second_part_of_same_article():
    summary = (
        "Превышение пределов необходимой обороны — это умышленные действия, "
        "явно не соответствующие характеру и опасности посягательства."
    )

    supported, reason = LegalGenerator._summary_check(summary, DEFENSE_CHUNKS, DEFENSE_CHUNKS[0])

    assert supported is True, reason


def test_summary_check_rejects_truncated_answer():
    summary = (
        "Кража, совершенная лицом, подвергнутым административному наказанию, "
        "наказывается штрафом в размере до сорока тысяч рублей либо лишением…"
    )

    supported, reason = LegalGenerator._summary_check(summary, DEFENSE_CHUNKS, DEFENSE_CHUNKS[0])

    assert supported is False
    assert "обрывается" in reason


def test_summary_check_rejects_answer_about_neighbouring_article():
    chunks = [
        {
            "code": "УК РФ",
            "article_num": "158",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158, часть 1",
            "article_title": "Кража",
            "text": (
                "Кража, то есть тайное хищение чужого имущества, наказывается штрафом "
                "в размере до восьмидесяти тысяч рублей либо лишением свободы на срок до двух лет."
            ),
            "score": 1.0,
        },
        {
            "code": "УК РФ",
            "article_num": "158.1",
            "part_num": "1",
            "full_citation": "УК РФ, Статья 158.1",
            "article_title": "Мелкое хищение",
            "text": (
                "Мелкое хищение чужого имущества, совершенное лицом, подвергнутым "
                "административному наказанию за мелкое хищение, наказывается штрафом "
                "в размере до сорока тысяч рублей либо лишением свободы на срок до одного года."
            ),
            "score": 0.9,
        },
    ]
    summary = (
        "Лицо, ранее подвергнутое административному наказанию за мелкое хищение, "
        "за повторное мелкое хищение наказывается штрафом до сорока тысяч рублей "
        "или лишением свободы до одного года."
    )

    supported, reason = LegalGenerator._summary_check(summary, chunks, chunks[0])

    assert supported is False
    assert "другую норму" in reason
