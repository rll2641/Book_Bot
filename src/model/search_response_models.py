from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum

class WorkflowPath(str, Enum):
    """워크플로우 경로"""
    RETRIEVER_FIRST = "retriever_first"
    RETRIEVER_THEN_ALADIN = "retriever_then_aladin"
    ERROR = "error"

class SearchSource(str, Enum):
    """검색 소스"""
    INTERNAL_DATABASE = "internal_database"
    ALADIN_API = "aladin_api"

class WorkflowInfo(BaseModel):
    """워크플로우 정보"""
    workflow_type: str = Field(description="워크플로우 타입")
    nodes: List[str] = Field(description="그래프 노드 목록")
    decision_points: List[str] = Field(description="의사결정 지점 목록")
    endpoints: List[str] = Field(description="엔드포인트 목록")
    agents_used: List[str] = Field(description="사용된 에이전트 목록")

class SearchMetadata(BaseModel):
    """검색 메타데이터"""
    workflow_path: WorkflowPath = Field(description="실행된 워크플로우 경로")
    sources_used: List[SearchSource] = Field(description="사용된 검색 소스 목록")
    retriever_used: bool = Field(description="벡터 DB 검색 사용 여부")
    aladin_used: bool = Field(description="알라딘 API 검색 사용 여부")
    execution_time_ms: Optional[int] = Field(default=None, description="실행 시간 (밀리초)")
    total_nodes_executed: int = Field(description="실행된 노드 수")

class AgentResult(BaseModel):
    """개별 에이전트 실행 결과"""
    success: bool = Field(description="실행 성공 여부")
    response: str = Field(description="에이전트 응답 텍스트")
    error: Optional[str] = Field(default=None, description="에러 메시지")
    execution_time_ms: Optional[int] = Field(default=None, description="실행 시간")
    source: Optional[str] = Field(default=None, description="응답 소스")

class BookSearchResult(BaseModel):
    """도서 검색 결과"""
    query: str = Field(description="사용자 검색 질의")
    final_response: str = Field(description="최종 응답 텍스트")
    metadata: SearchMetadata = Field(description="검색 메타데이터")
    retriever_result: Optional[AgentResult] = Field(default=None, description="벡터 DB 검색 결과")
    aladin_result: Optional[AgentResult] = Field(default=None, description="알라딘 API 검색 결과")
    workflow_info: Optional[WorkflowInfo] = Field(default=None, description="워크플로우 정보")

class SearchStatistics(BaseModel):
    """검색 통계"""
    total_searches: int = Field(description="총 검색 횟수")
    vector_db_hits: int = Field(description="벡터 DB 히트 수")
    api_fallbacks: int = Field(description="API 폴백 수")
    average_response_time_ms: float = Field(description="평균 응답 시간")
    success_rate: float = Field(description="성공률 (0-1)")

class HealthStatus(BaseModel):
    """시스템 건강 상태"""
    vector_db_status: str = Field(description="벡터 DB 상태")
    aladin_api_status: str = Field(description="알라딘 API 상태")
    workflow_engine_status: str = Field(description="워크플로우 엔진 상태")
    last_check: datetime = Field(description="마지막 확인 시간")
    
class SystemInfo(BaseModel):
    """시스템 정보"""
    version: str = Field(description="시스템 버전")
    workflow_info: WorkflowInfo = Field(description="워크플로우 구성 정보")
    health_status: HealthStatus = Field(description="시스템 건강 상태")
    statistics: SearchStatistics = Field(description="검색 통계")