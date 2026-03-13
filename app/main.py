"""
FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

app = FastAPI(
    title="Chatbot Hỗ Trợ Sinh Viên",
    description=(
        "RAG-based Vietnamese student support chatbot "
        "powered by LangChain + Chroma + sentence-transformers."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/v1")


@app.get("/health", tags=["ops"], summary="Health check")
async def health():
    return {"status": "ok"}
