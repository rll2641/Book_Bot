from pydantic import BaseModel, Field
from typing import Optional, List, Literal

class SearchStrategy(BaseModel):
    """검색 전략 결정"""
    retriever_type: Literal["metadata", "description", "hybrid"] = Field(
        description="사용할 리트리버 타입"
    )
    reasoning: str = Field(description="리트리버 선택 이유")

class MetadataFilters(BaseModel):
    """메타데이터 필터링 조건"""
    # 범위 검색 필드
    min_price: Optional[int] = Field(None, description="최소 가격")
    max_price: Optional[int] = Field(None, description="최대 가격")
    pub_date_after: Optional[str] = Field(None, description="출간일 이후 (YYYY-MM-DD)")
    pub_date_before: Optional[str] = Field(None, description="출간일 이전 (YYYY-MM-DD)")
    min_best_rank: Optional[int] = Field(None, description="최소 베스트 순위")
    max_best_rank: Optional[int] = Field(None, description="최대 베스트 순위")
    min_stock: Optional[int] = Field(None, description="최소 재고")
    
    # 키워드 검색 필드
    title_keywords: Optional[List[str]] = Field(None, description="제목 키워드")
    author_keywords: Optional[List[str]] = Field(None, description="저자 키워드")
    category_keywords: Optional[List[str]] = Field(None, description="카테고리 키워드")
    
class QueryAnalysis(BaseModel):
    """사용자 쿼리 분석 결과"""
    search_strategy: SearchStrategy
    metadata_filters: Optional[MetadataFilters] = None
    search_keywords: str = Field(description="핵심 검색 키워드 (필터 조건 제외)")
    n_results: int = Field(default=5, description="검색 결과 수")

    