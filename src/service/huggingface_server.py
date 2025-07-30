from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager

from src.config.logger_config import Logger

try:
    from tools.embedding.embed_manager import BookEmbeddingManager
    from tools.embedding.embedding_strategy import QuestionEmbeddingStrategy
except ImportError:
    print("Warning: src.tools 모듈을 찾을 수 없습니다. 로컬 테스트 모드로 실행합니다.")
    BookEmbeddingManager = None
    QuestionEmbeddingStrategy = None

"""
FastAPI 로 hugginface server 구동
"""


logger = Logger.get()

embedding_manager = None
question_strategy = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    서버 시작/종료 시 실행되는 lifespan 이벤트 핸들러
    """

    global embedding_manager, question_strategy
    
    logger.info("도서 질문 임베딩 컴포넌트 로딩 중...")
    
    try:
        if BookEmbeddingManager is None or QuestionEmbeddingStrategy is None:
            raise ImportError("임베딩 모듈을 찾을 수 없습니다.")
        
        embedding_manager = BookEmbeddingManager()
        
        question_strategy = QuestionEmbeddingStrategy()
        
        logger.info("임베딩 컴포넌트 로딩 완료!")
        logger.info(f"사용 모델: {question_strategy.get_model_name()}")
        logger.info(f"임베딩 차원: {question_strategy.get_dimension()}")
        
    except Exception as e:
        logger.error(f"임베딩 컴포넌트 로딩 실패: {e}")
        raise e
    
    yield
    
    logger.info("서버 종료 - 정리 작업 완료")

app = FastAPI(
    title="Book Question Embedding API", 
    version="1.0.0",
    lifespan=lifespan
)

class QuestionRequest(BaseModel):
    question: str

class EmbeddingResponse(BaseModel):
    embedding: List[float]
    model_name: str
    dimension: int
    question: str

@app.get("/")
async def root():
    return {
        "message": "도서 검색용 질문 임베딩 API",
        "purpose": "크로마DB 검색을 위한 사용자 질문 임베딩",
        "model": question_strategy.get_model_name() if question_strategy else "로딩 중...",
        "dimension": question_strategy.get_dimension() if question_strategy else "로딩 중...",
        "status": "ready" if embedding_manager is not None else "loading",
        "compatible_with": "기존 BookEmbeddingManager 시스템"
    }

@app.get("/health")
async def health_check():
    """헬스 체크"""
    if embedding_manager is None or question_strategy is None:
        raise HTTPException(status_code=503, detail="임베딩 컴포넌트가 아직 로딩되지 않았습니다")
    return {
        "status": "healthy", 
        "embedding_manager": "loaded",
        "question_strategy": "loaded",
        "model": question_strategy.get_model_name(),
        "ready_for_questions": True
    }

@app.post("/embed-question", response_model=EmbeddingResponse)
async def embed_user_question(request: QuestionRequest):
    """
    사용자 질문을 임베딩하여 크로마DB 검색에 사용
    기존 QuestionEmbeddingStrategy를 활용
    """
    if question_strategy is None:
        raise HTTPException(status_code=503, detail="질문 임베딩 전략이 아직 로딩되지 않았습니다")
    
    try:
        logger.info(f"사용자 질문 임베딩: '{request.question}'")
        
        embedding = question_strategy.embed_text(request.question)
        
        logger.info(f"임베딩 완료 - 차원: {len(embedding)}")
        
        return EmbeddingResponse(
            embedding=embedding,
            model_name=question_strategy.get_model_name(),
            dimension=question_strategy.get_dimension(),
            question=request.question
        )
        
    except Exception as e:
        logger.error(f"질문 임베딩 실패: {e}")
        raise HTTPException(status_code=500, detail=f"임베딩 처리 중 오류 발생: {str(e)}")

@app.post("/embed-question-manager")
async def embed_question_with_manager(request: QuestionRequest):
    """
    BookEmbeddingManager를 통한 질문 임베딩 (기존 시스템과 완전 호환)
    """
    if embedding_manager is None:
        raise HTTPException(status_code=503, detail="임베딩 매니저가 아직 로딩되지 않았습니다")
    
    try:
        logger.info(f"매니저를 통한 질문 임베딩: '{request.question}'")
        
        chunk = {
            'text': request.question,
            'content_type': 'user_question'
        }
        
        embedded_chunks = embedding_manager.embed_chunks([chunk])
        embedding = embedded_chunks[0]['embedding']
        
        logger.info(f"매니저 임베딩 완료 - 차원: {len(embedding)}")
        
        return {
            "embedding": embedding,
            "model_name": embedded_chunks[0]['embedding_model'],
            "dimension": embedded_chunks[0]['embedding_dimension'],
            "embedding_type": embedded_chunks[0]['embedding_type'],
            "question": request.question,
            "method": "BookEmbeddingManager"
        }
        
    except Exception as e:
        logger.error(f"매니저 임베딩 실패: {e}")
        raise HTTPException(status_code=500, detail=f"매니저 임베딩 처리 중 오류 발생: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """모델 정보 조회"""
    if question_strategy is None:
        raise HTTPException(status_code=503, detail="임베딩 전략이 아직 로딩되지 않았습니다")
    
    return {
        "model_name": question_strategy.get_model_name(),
        "dimension": question_strategy.get_dimension(),
        "purpose": "사용자 질문을 임베딩하여 크로마DB에서 유사한 도서 검색",
        "language_support": "다국어 (한국어 포함)",
        "strategy_type": "QuestionEmbeddingStrategy",
        "factory_managed": True,
        "ready": True
    }

@app.get("/strategies")
async def get_available_strategies():
    """사용 가능한 임베딩 전략 조회"""
    if embedding_manager is None:
        raise HTTPException(status_code=503, detail="임베딩 매니저가 아직 로딩되지 않았습니다")
    
    strategies_info = {}
    for strategy_name, strategy in embedding_manager.strategies.items():
        strategies_info[strategy_name] = {
            "model_name": strategy.get_model_name(),
            "dimension": strategy.get_dimension(),
            "strategy_class": strategy.__class__.__name__
        }
    
    return {
        "available_strategies": strategies_info,
        "current_question_strategy": "user_question"
    }

