import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

import app.api as api_module
from app.api import app


@pytest.fixture
def client():
    # Создаем мок пайплайна для быстрого изолированного тестирования API
    mock_pipeline = MagicMock()
    mock_pipeline.retriever.metadata = [{"article_num": "158"}] * 10
    mock_pipeline.retriever.retrieve.return_value = [
        {
            "code": "УК РФ",
            "chapter": "Глава 21",
            "article_num": "158",
            "article_title": "Кража",
            "full_citation": "УК РФ, Статья 158",
            "text": "Тайное хищение чужого имущества",
            "score": 0.85,
            "retrieval_mode": "hybrid_rrf"
        }
    ]
    mock_pipeline.answer_query.return_value = {
        "query": "Какая ответственность за кражу?",
        "filter_code": "УК РФ",
        "answer": "Согласно статье 158 УК РФ, кража наказывается штрафом.",
        "retrieved_chunks": [
            {
                "code": "УК РФ",
                "chapter": "Глава 21",
                "article_num": "158",
                "article_title": "Кража",
                "full_citation": "УК РФ, Статья 158",
                "text": "Тайное хищение чужого имущества",
                "score": 0.85,
                "retrieval_mode": "hybrid_rrf"
            }
        ],
        "faithfulness": {
            "status": "VERIFIED",
            "faithfulness_score": 1.0,
            "cited_articles": ["158"],
            "verified_articles": ["158"],
            "hallucinated_articles": []
        },
        "metrics": {
            "retrieval_time_sec": 0.02,
            "generation_time_sec": 1.5,
            "total_time_sec": 1.52,
            "generated_tokens": 45,
            "tokens_per_sec": 30.0,
            "vram_allocated_mb": 950.0
        }
    }
    
    api_module.pipeline_instance = mock_pipeline
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Юридический RAG-ассистент" in response.text
    assert "<!DOCTYPE html>" in response.text


def test_api_info_endpoint(client):
    response = client.get("/api")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert data["service"] == "Legal RAG Assistant API"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "device" in data
    assert data["total_corpus_chunks"] == 10


def test_retrieve_endpoint(client):
    payload = {
        "query": "Ответственность за кражу",
        "filter_code": "УК РФ",
        "top_k": 1,
        "mode": "hybrid"
    }
    response = client.post("/api/v1/retrieve", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 1
    assert data["chunks"][0]["article_num"] == "158"
    assert data["chunks"][0]["code"] == "УК РФ"


def test_generate_endpoint(client):
    payload = {
        "query": "Какая ответственность за кражу?",
        "filter_code": "УК РФ",
        "top_k": 3,
        "mode": "hybrid"
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "faithfulness" in data
    assert data["faithfulness"]["status"] == "VERIFIED"
    assert data["faithfulness"]["faithfulness_score"] == 1.0
