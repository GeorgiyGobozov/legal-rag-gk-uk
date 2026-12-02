import pytest
from pathlib import Path
from src.data_prep import (
    extract_text_from_file,
    detect_code_type,
    parse_legal_structure
)

def test_detect_code_type():
    assert detect_code_type("", "gk_rf.txt") == "ГК РФ"
    assert detect_code_type("", "uk_rf_articles.pdf") == "УК РФ"
    assert detect_code_type("Уголовного кодекса Российской Федерации", "law.txt") == "УК РФ"
    assert detect_code_type("Гражданский кодекс РФ", "doc.txt") == "ГК РФ"

def test_parse_legal_structure():
    sample_text = """
Глава 1. Сделки
Статья 153. Понятие сделки
1. Сделками признаются действия граждан.
2. Сделки могут быть двух- или многосторонними.
"""
    chunks = parse_legal_structure(sample_text, "ГК РФ")
    assert len(chunks) == 2
    assert chunks[0]["code"] == "ГК РФ"
    assert chunks[0]["article_num"] == "153"
    assert chunks[0]["part_num"] == "1"
    assert "действия граждан" in chunks[0]["text"]
    assert chunks[0]["full_citation"] == "ГК РФ, Статья 153, часть 1"
    assert chunks[1]["part_num"] == "2"

def test_processed_corpus_exists():
    corpus_path = Path("data/processed/legal_corpus.jsonl")
    assert corpus_path.exists(), "Корпус legal_corpus.jsonl должен существовать после запуска data_prep"
