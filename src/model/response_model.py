from pydantic import BaseModel, Field
from typing import Optional, TypeVar, Generic
from datetime import datetime
from enum import Enum

T = TypeVar('T')

'''
    클래스 정의 : 응답 상태 정의 (ENUM)
'''
class ResponseStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    PARTIAL_SUCCESS = "partial_success"

class ApiResponse(BaseModel, Generic[T]):
    status: ResponseStatus
    message: str = ''
    content: Optional[T] = None
    timestamp: datetime = Field(default_factory=datetime.now())
    error_code: Optional[str] = None
    
    @classmethod
    def success(cls, content: T, message: str = "성공") -> 'ApiResponse[T]':
        return cls (
            status = ResponseStatus.SUCCESS,
            message = message,
            content = content
        )

    @classmethod
    def error(cls, message: str, error_code: Optional[str] = None) -> 'ApiResponse[T]':
        return cls (
            status = ResponseStatus.ERROR,
            message = message,
            error_code = error_code
        )
        
    @classmethod
    def partial_success(cls, content: T, message: str = "부분 성공") -> 'ApiResponse[T]':
        return cls (
            status = ResponseStatus.PARTIAL_SUCCESS,
            message = message,
            content = content
        )
        
