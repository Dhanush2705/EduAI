from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from database import init_db
from services.ai_service import ai_service
from services.embedding_service import embedding_service

from routers.auth_router import router as auth_router
from routers.subjects_router import router as subjects_router
from routers.documents_router import router as documents_router
from routers.rag_router import router as rag_router
from routers.questions_router import router as questions_router
from routers.tests_router import router as tests_router
from routers.attempts_router import router as attempts_router
from routers.dashboard_router import router as dashboard_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="EduAI API",
    description="AI-Powered Personalised Student Exam Preparation Platform using RAG, LLMs, and Bloom's Taxonomy",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount EduAI Routers
app.include_router(auth_router)
app.include_router(subjects_router)
app.include_router(documents_router)
app.include_router(rag_router)
app.include_router(questions_router)
app.include_router(tests_router)
app.include_router(attempts_router)
app.include_router(dashboard_router)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "ai_mode": ai_service.get_mode(),
        "llm_provider": ai_service.provider,
        "embedding_provider": embedding_service.provider,
        "supported_formats": [ext.lstrip(".") for ext in settings.ALLOWED_EXTENSIONS],
    }


@app.get("/")
def root():
    return {
        "app": "EduAI Backend",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
