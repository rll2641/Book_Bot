from pydantic import BaseModel, Field
from typing import List, Dict, Any


class BookResult(BaseModel):
    """
    크로마 DB 저장 응답 클래스
        각 응답 상황 별 함수 정의
    """
    
    total_books: int = Field(description="총 처리 대상 책 수")
    success_count: int = Field(description="성공한 책의 수")
    error_count: int = Field(description="실패한 책의 수")
    total_chunks_saved: int = Field(description="총 저장된 청크 수")
    failed_books: List[Dict[str, Any]] = Field(description="실패한 책의 정보")
    
    @classmethod
    def create_success(cls, total_books: int, success_count: int, total_chunks_saved: int) -> 'BookResult':
       return cls (
           total_books = total_books,
           success_count = success_count,
           error_count = 0,
           total_chunks_saved = total_chunks_saved,
           failed_books = []
       ) 
       
    @classmethod
    def create_partial_success(cls, total_books: int, success_count: int, 
                        total_chunks_saved: int, error_count: int, failed_books: List[Dict[str, Any]]) -> 'BookResult':
        return cls (
            total_books = total_books,
            success_count = success_count,
            error_count = error_count,
            total_chunks_saved = total_chunks_saved,
            failed_books = failed_books
        )
        
    @classmethod
    def create_error(cls, total_books: int, error_message: str) -> 'BookResult':
        return  cls (
            total_books = total_books,
            success_count = 0,
            error_count = total_books,
            total_chunks_saved = 0,
            failed_books = [{'title': 'Unknown', 'isbn': 'Unknown', 'error': error_message}]
        )
    
