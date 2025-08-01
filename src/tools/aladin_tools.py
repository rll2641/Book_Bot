from langchain_core.tools import BaseTool
from pydantic import Field

from src.tools.aladin_manager import AladinAPIManager


class AladinSearchTool(BaseTool):
    """
    알라딘 API를 사용하여 도서를 검색하는 Tool
    벡터DB에서 찾지 못한 경우 외부 API로 최신 도서 정보를 검색할 때 사용한다.

    Attributes:
        name(str): Tool 이름
        description(str): Tool 설명
        api_manager: 알라딘 API 통신 객체
    """
    
    name: str = "aladin_api_search"
    description: str = """
    알라딘 API를 사용하여 도서를 검색한다.
    벡터DB에서 찾지 못한 경우 외부 API로 최신 도서 정보를 검색할 때 사용한다.
    
     매개변수:
    - query: 검색명 
    """
    
    api_manager: AladinAPIManager = Field(description="알라딘 API 매니저")
    
    def __init__(self, api_manager: AladinAPIManager, **kwargs):
        super().__init__(api_manager = api_manager, **kwargs)
        
    def _run(self, user_query: str) -> str:
        """
        알라딘 API 를 사용해서 도서 검색 결과를 반환하는 함수

        Args:
            user_query(str): 사용자 질문

        Returns:
            str: 알라딘 API 응답
        """
        
        books = self.api_manager.search_books(user_query)
        
        if not books:
            return f"{user_query}에 대한 검색 결과를 찾을 수 없습니다."
        
        result = f"알라딘 API 검색 결과 (총 {len(books)}건:\n\n)"
        
        for i, book in enumerate(books[:10], 1):  # 상위 10개만 표시
            result += f"{i}. **{book['title']}**\n"
            result += f"   - 저자: {book['author']}\n"
            result += f"   - 출판사: {book['publisher']}\n"
            result += f"   - 출간일: {book['pub_date']}\n"
            result += f"   - 정가: {book['price_standard']:,}원\n"
            result += f"   - 판매가: {book['price_sales']:,}원\n"
            if book['description']:
                desc = book['description'][:100] + "..." if len(book['description']) > 100 else book['description']
                result += f"   - 설명: {desc}\n"
            result += f"   - ISBN: {book['isbn']}\n"
            result += "\n"
        
        if len(books) > 10:
            result += f"... 외 {len(books) - 10}건 더 있습니다.\n"
        
        return result
    
