import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, Literal

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

from src.pipeline import LegalRAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Глобальный инстанс RAG-пайплайна
pipeline_instance: Optional[LegalRAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Жизненный цикл сервиса: загрузка индексов и моделей при старте."""
    global pipeline_instance
    if pipeline_instance is None:
        logger.info("Инициализация RAG-конвейера (FastAPI startup)...")
        try:
            pipeline_instance = LegalRAGPipeline(config_path="configs/config.yaml")
            logger.info("RAG-конвейер успешно загружен и готов к приему запросов.")
        except Exception as e:
            logger.error(f"Ошибка при инициализации пайплайна: {e}")
            pipeline_instance = None
    yield
    logger.info("Остановка сервиса API...")


app = FastAPI(
    title="Legal RAG Assistant API (ГК РФ & УК РФ)",
    description=(
        "RESTful микросервис для юридического консультационного ассистента по Гражданскому и Уголовному кодексам РФ. "
        "Включает гибридный поиск (BM25 + SBERT RRF), генерацию на базе Qwen2.5-0.5B и верификацию цитирования (Faithfulness Guard)."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Разрешаем CORS для веб-клиентов
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Монтирование статических файлов веб-интерфейса
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# --- Pydantic Схемы данных ---

class HealthResponse(BaseModel):
    status: str = Field(..., description="Статус сервиса (ok / degraded)")
    device: str = Field(..., description="Устройство инференса (cuda / cpu)")
    vram_allocated_mb: float = Field(..., description="Выделенная память GPU в МБ")
    total_corpus_chunks: int = Field(..., description="Количество проиндексированных правовых норм")


class RetrieveRequest(BaseModel):
    query: str = Field(..., json_schema_extra={"example": "Какая ответственность предусмотрена за кражу чужого имущества?"})
    filter_code: Optional[str] = Field(None, description="Фильтр по кодексу ('ГК РФ' или 'УК РФ')", json_schema_extra={"example": "УК РФ"})
    top_k: int = Field(5, ge=1, le=10, description="Количество релевантных статей")
    mode: str = Field("hybrid", description="Режим поиска: 'hybrid' (BM25+SBERT) или 'dense' (SBERT)", json_schema_extra={"example": "hybrid"})


class LegalChunk(BaseModel):
    code: str
    chapter: str
    article_num: str
    article_title: Optional[str] = None
    full_citation: str
    text: str
    score: float
    retrieval_mode: str


class RetrieveResponse(BaseModel):
    query: str
    filter_code: Optional[str]
    mode: str
    count: int
    chunks: List[LegalChunk]
    retrieval_time_sec: float


class GenerateRequest(BaseModel):
    query: str = Field(..., json_schema_extra={"example": "В каких случаях гражданин признается умершим?"})
    filter_code: Optional[str] = Field(None, description="Фильтр по кодексу", json_schema_extra={"example": "ГК РФ"})
    top_k: int = Field(5, ge=1, le=10, description="Количество статей контекста")
    mode: str = Field("hybrid", description="Режим поиска ('hybrid' или 'dense')", json_schema_extra={"example": "hybrid"})
    answer_mode: Optional[Literal["grounded", "hybrid", "llm"]] = Field(
        None,
        description=(
            "Режим генерации: 'grounded' (без LLM, экстрактивный + «Итоговый ответ»), "
            "'hybrid' (добавить проверяемую квалификацию Qwen под FaithfulnessGuard), "
            "'llm' (более развёрнутый сгенерированный ответ под тем же guard; при отказе — fallback). "
            "По умолчанию — из конфига."
        ),
        json_schema_extra={"example": "grounded"},
    )


class FaithfulnessInfo(BaseModel):
    status: str = Field(
        ...,
        description=(
            "VERIFIED, EXTRACTIVE_GROUNDED, PARTIALLY_VERIFIED, "
            "EXTRACTIVE_ECHO, UNGROUNDED, REFUSAL_GROUNDED или HALLUCINATION_DETECTED"
        ),
    )
    faithfulness_score: float = Field(..., description="Оценка от 0.0 до 1.0")
    cited_articles: List[str]
    verified_articles: List[str]
    hallucinated_articles: List[str]
    support_score: float = Field(0.0, description="Доля смысловых основ ответа, найденных в источнике")
    echo_detected: bool = Field(False, description="Похоже ли, что модель просто переписала контекст")
    unsupported_numbers: List[str] = Field(default_factory=list)
    unsupported_sanctions: List[str] = Field(default_factory=list)


class GenerateResponse(BaseModel):
    query: str
    answer: str
    answer_kind: Optional[str] = Field(
        None, description="extractive, extractive+llm, extractive_fallback или refusal"
    )
    final_answer: Optional[str] = Field(
        None, description="Краткий итоговый ответ на поставленный вопрос (grounded; без новых фактов)"
    )
    generated_answer: Optional[str] = Field(
        None, description="Сырой сгенерированный текст Qwen (если вызывался); НЕ является достоверным без guard"
    )
    generated_answer_supported: Optional[bool] = Field(
        None, description="Прошла ли генерация FaithfulnessGuard"
    )
    generated_answer_warning: Optional[str] = Field(
        None, description="«Ответ недостоверный…», если генерация не прошла проверку"
    )
    generated_answer_explanation: Optional[str] = Field(
        None, description="Почему черновик LLM недостоверен / не юридический вывод"
    )
    truncated: bool = Field(False, description="Был ли сокращён текст нормы в ответе")
    faithfulness: FaithfulnessInfo
    retrieved_chunks: List[LegalChunk]
    metrics: Dict[str, Any]


# --- Эндпоинты API и Веб-интерфейса ---

@app.get("/", response_class=HTMLResponse, tags=["Веб-интерфейс"])
async def root():
    """Главная страница: интерактивный юридический веб-интерфейс."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>Legal RAG Assistant</h1><p>Веб-интерфейс доступен в /static/index.html</p>")


@app.get("/api", tags=["Общие"])
async def api_info():
    """Служебная информация об API."""
    return {
        "service": "Legal RAG Assistant API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Мониторинг"])
async def health_check():
    """Проверка доступности модели, GPU и индексов."""
    if pipeline_instance is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline не инициализирован")
        
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    corpus_size = len(pipeline_instance.retriever.metadata) if pipeline_instance.retriever else 0
    
    return HealthResponse(
        status="ok",
        device=device_name,
        vram_allocated_mb=vram_mb,
        total_corpus_chunks=corpus_size
    )


@app.post("/api/v1/retrieve", response_model=RetrieveResponse, tags=["Правовой поиск"])
async def retrieve_articles(req: RetrieveRequest):
    """Поиск релевантных статей ГК РФ и УК РФ по запросу пользователя."""
    if pipeline_instance is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline не инициализирован")
        
    t0 = time.time()
    try:
        chunks = pipeline_instance.retriever.retrieve(
            query=req.query,
            top_k=req.top_k,
            filter_code=req.filter_code,
            mode=req.mode
        )
    except Exception as e:
        logger.error(f"Ошибка при выполнении поиска: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    ret_time = round(time.time() - t0, 3)
    formatted_chunks = [
        LegalChunk(
            code=c["code"],
            chapter=c.get("chapter", ""),
            article_num=str(c.get("article_num", "")),
            article_title=c.get("article_title"),
            full_citation=c.get("full_citation", f"{c['code']}, Статья {c.get('article_num')}"),
            text=c.get("text", ""),
            score=c.get("score", 0.0),
            retrieval_mode=c.get("retrieval_mode", req.mode)
        )
        for c in chunks
    ]
    
    return RetrieveResponse(
        query=req.query,
        filter_code=req.filter_code,
        mode=req.mode,
        count=len(formatted_chunks),
        chunks=formatted_chunks,
        retrieval_time_sec=ret_time
    )


@app.post("/api/v1/generate", response_model=GenerateResponse, tags=["Генерация ответа"])
async def generate_legal_advice(req: GenerateRequest):
    """
    Полный цикл правовой консультации:
    1. Поиск релевантных статей (BM25 + SBERT RRF).
    2. Генерация ответа юридическим стилем (Qwen2.5-0.5B).
    3. Контроль достоверности и фильтрация галлюцинаций (Faithfulness Guard).
    """
    if pipeline_instance is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline не инициализирован")
        
    try:
        result = pipeline_instance.answer_query(
            query=req.query,
            filter_code=req.filter_code,
            top_k=req.top_k,
            mode=req.mode,
            answer_mode=req.answer_mode,
        )
    except Exception as e:
        logger.error(f"Ошибка при формировании ответа: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    formatted_chunks = [
        LegalChunk(
            code=c["code"],
            chapter=c.get("chapter", ""),
            article_num=str(c.get("article_num", "")),
            article_title=c.get("article_title"),
            full_citation=c.get("full_citation", f"{c['code']}, Статья {c.get('article_num')}"),
            text=c.get("text", ""),
            score=c.get("score", 0.0),
            retrieval_mode=c.get("retrieval_mode", req.mode)
        )
        for c in result["retrieved_chunks"]
    ]
    
    faithfulness = result["faithfulness"]
    return GenerateResponse(
        query=result["query"],
        answer=result["answer"],
        answer_kind=result.get("answer_kind"),
        final_answer=result.get("final_answer"),
        generated_answer=result.get("generated_answer"),
        generated_answer_supported=result.get("generated_answer_supported"),
        generated_answer_warning=result.get("generated_answer_warning"),
        generated_answer_explanation=result.get("generated_answer_explanation"),
        truncated=bool(result.get("truncated", False)),
        faithfulness=FaithfulnessInfo(
            status=faithfulness["status"],
            faithfulness_score=faithfulness["faithfulness_score"],
            cited_articles=faithfulness["cited_articles"],
            verified_articles=faithfulness["verified_articles"],
            hallucinated_articles=faithfulness["hallucinated_articles"],
            support_score=faithfulness.get("support_score", 0.0),
            echo_detected=faithfulness.get("echo_detected", False),
            unsupported_numbers=faithfulness.get("unsupported_numbers", []),
            unsupported_sanctions=faithfulness.get("unsupported_sanctions", []),
        ),
        retrieved_chunks=formatted_chunks,
        metrics=result["metrics"]
    )
