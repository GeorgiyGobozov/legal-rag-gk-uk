import pytest
from src.evaluate import compute_retrieval_metrics, compute_generation_metrics

def test_compute_retrieval_metrics_rank1():
    retrieved = [
        {"article_num": "158", "code": "УК РФ"},
        {"article_num": "159", "code": "УК РФ"},
        {"article_num": "161", "code": "УК РФ"}
    ]
    res = compute_retrieval_metrics(retrieved, target_article="158", target_code="УК РФ")
    assert res["hit_1"] == 1.0
    assert res["hit_3"] == 1.0
    assert res["mrr"] == 1.0
    assert res["code_acc"] == 1.0

def test_compute_retrieval_metrics_rank2():
    retrieved = [
        {"article_num": "159", "code": "УК РФ"},
        {"article_num": "158", "code": "УК РФ"},
        {"article_num": "161", "code": "УК РФ"}
    ]
    res = compute_retrieval_metrics(retrieved, target_article="158", target_code="УК РФ")
    assert res["hit_1"] == 0.0
    assert res["hit_3"] == 1.0
    assert res["mrr"] == 0.5

def test_compute_retrieval_metrics_not_found():
    retrieved = [
        {"article_num": "105", "code": "УК РФ"},
        {"article_num": "109", "code": "УК РФ"}
    ]
    res = compute_retrieval_metrics(retrieved, target_article="158", target_code="УК РФ")
    assert res["hit_1"] == 0.0
    assert res["hit_3"] == 0.0
    assert res["mrr"] == 0.0

def test_compute_retrieval_metrics_refusal():
    # Негативные кейсы не участвуют в retrieval-метриках: иначе отказ
    # автоматически давал бы Hit=1 и завышал качество поиска.
    res = compute_retrieval_metrics([], target_article=None, target_code="Отказ")
    assert res["hit_1"] == 0.0
    assert res["hit_5"] == 0.0
    assert res["mrr"] == 0.0

def test_compute_generation_metrics():
    gen_text = "Кража - это тайное хищение чужого имущества, наказывается штрафом."
    expected_kw = ["тайное хищение", "штрафом"]
    res = compute_generation_metrics(gen_text, expected_kw)
    assert res["keyword_coverage"] == 1.0
    assert res["rougeL_f"] > 0.0
