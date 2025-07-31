from langchain.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from typing import Any
import json

from src.retriever.chroma_retriever import MetadataRetriever, HybridRetriever
from src.model.retriever_models import *
from src.util.prompt_template import BookSearchPrompts

GPT_VERSION = "gpt-3.5-turbo"


class FilterMakerTool(BaseTool):
    """
    사용자의 자연어 질문을 분석하여 검색 전략과 메타데이터 필터를 생성하는 Tool

    Attributes:
        name(str): Tool 이름
        description(str): Tool 설명
    """
    
    name: str = "filter_maker"
    description: str = "사용자의 자연어 질문을 분석하여 검색 전략과 메타데이터 필터를 생성합니다..."

    def _run(self, user_query: str) -> str:
        """
        프롬프트, LLM 모델, Parser 으로 Chain 구성하여 결과 반환하는 함수

        Args:
            user_query(str): 사용자 질문
        
        Returns:
            str: LLM 응답
        """

        try:
            llm = ChatOpenAI(model=GPT_VERSION, temperature=0)
            parser = PydanticOutputParser(pydantic_object=QueryAnalysis)

            prompts = BookSearchPrompts()
            prompt_template_info = prompts.templates["query_parser"]
            prompt = PromptTemplate(
                template=prompt_template_info.template,
                input_variables=prompt_template_info.input_variables,
                partial_variables={"format_instructions": parser.get_format_instructions()}
            )

            chain = prompt | llm | parser
            result = chain.invoke({"user_query": user_query})

            return json.dumps(result.dict(), ensure_ascii=False, indent=2)
        except Exception as e:
            fallback = QueryAnalysis(
                search_strategy=SearchStrategy(retriever_type="description", reasoning=f"분석 오류: {str(e)}"),
                metadata_filters=None,
                search_keywords=user_query,
                n_results=5
            )
            return json.dumps(fallback.dict(), ensure_ascii=False, indent=2)

class MetadataSearchTool(BaseTool):
    """
    메타데이터 필터를 사용한 정확한 조건 검색을 수행하는 Tool

    Attributes:
        name(str): Tool 이름
        description(str): Tool 설명
        metadata_retriever: Vector DB 에서 메타데이터를 검색하는 Retriever
    """
    
    name: str = "metadata_search"
    description: str = "메타데이터 필터를 사용한 정확한 조건 검색을 수행합니다. filter_maker의 전체 출력을 JSON 문자열로 입력받습니다."
    
    metadata_retriever: MetadataRetriever

    def _run(self, search_request_json: str) -> str:
        """
        filtermaker 의 결과값으로 Vector DB 에 검색하여 결과 반환하는 함수

        Args:
            search_request_json(str): filter_maker 로 만든 filter string
        
        Returns:
            str: Vector DB 조회 결과
                - search_type: 검색 대상
                - total_found: 검색 결과 개수
                - results: 검색 결과
                - error: 에러 메세지
        """

        try:
            analysis_data = json.loads(search_request_json)
            query_analysis = QueryAnalysis(**analysis_data)
            
            results = self.metadata_retriever.search(
                query=query_analysis.search_keywords,
                n_results=query_analysis.n_results,
                filters=query_analysis.metadata_filters
            )
            formatted_results = [
                {
                    "title": r.metadata.get("title", "제목 없음"),
                    "author": r.metadata.get("author", "저자 미상"),
                    "price": r.metadata.get("priceSales", "가격 정보 없음"),
                    "category": r.metadata.get("category", "카테고리 없음"),
                    "pub_date": r.metadata.get("pubDate", "출간일 없음"),
                    "description": r.content[:200] + "..." if len(r.content) > 200 else r.content,
                    "score": round(r.score, 3),
                    "isbn": r.metadata.get("isbn", ""),
                    "search_type": r.search_type
                } for r in results
            ]
            return json.dumps({"search_type": "metadata", "total_found": len(formatted_results), "results": formatted_results}, ensure_ascii=False, indent=2)
        except Exception as e:
            return json.dumps({"error": f"메타데이터 검색 실패: {str(e)}", "search_type": "metadata"}, ensure_ascii=False)

class DescriptionSearchTool(BaseTool):
    """
    메타데이터 필터를 사용한 정확한 조건 검색을 수행하는 Tool

    Attributes:
        name(str): Tool 이름
        description(str): Tool 설명
        description_retriever: Vector DB 에서 description 를 검색하는 Retriever
    """

    name: str = "description_search"
    description: str = "도서의 설명/내용을 기반으로 의미적 검색을 수행합니다. 감정적이거나 추상적인 표현으로 책을 찾을 때 사용하세요."
    description_retriever: Any = None
    
    def __init__(self, description_retriever):
        super().__init__()
        self.description_retriever = description_retriever
    
    def _run(self, query: str, n_results: int = 5) -> str:
        """
        filtermaker 의 결과값으로 Vector DB 에 검색하여 결과 반환하는 함수

        Args:
            query(str): filter_maker 로 만든 filter string
            n_results(int): 검색 결과 개수
        
        Returns:
            str: Vector DB 조회 결과
                - search_type: 검색 대상
                - total_found: 검색 결과 개수
                - results: 검색 결과
                - message: 메세지
                - error: 에러 메세지
        """

        try:
            if query.startswith('{') and query.endswith('}'):
                parsed_query = json.loads(query)
                search_query = parsed_query.get('query', query)
                n_results = parsed_query.get('n_results', n_results)
            else:
                search_query = query
            
            results = self.description_retriever.search(
                query=search_query, 
                n_results=n_results
            )
            
            if not results:
                return json.dumps({
                    "search_type": "description",
                    "total_found": 0,
                    "results": [],
                    "message": "검색 결과가 없습니다."
                }, ensure_ascii=False, indent=2)
            
            formatted_results = []
            for result in results:
                metadata = result.metadata
                
                price = metadata.get('price', '가격 정보 없음')
                if isinstance(price, (int, float)) and price > 0:
                    price_str = f"{int(price):,}원"
                else:
                    price_str = "가격 정보 없음"
                
                pub_date = metadata.get('pub_date', '출간일 없음')
                if pub_date and pub_date != '출간일 없음':
                    try:
                        if 'T' in pub_date:
                            pub_date = pub_date.split('T')[0]
                        if len(pub_date) >= 4:
                            pub_date = pub_date[:4] + '년'
                    except:
                        pass
                
                formatted_result = {
                    "title": metadata.get('title', '제목 없음'),
                    "author": metadata.get('author', '저자 미상'),
                    "price": price_str,
                    "category": metadata.get('category', '카테고리 없음'),
                    "pub_date": pub_date,
                    "description": result.content[:200] + "..." if len(result.content) > 200 else result.content,
                    "score": round(result.score, 3),
                    "isbn": metadata.get('isbn', ''),
                    "search_type": result.search_type
                }
                formatted_results.append(formatted_result)
            
            response = {
                "search_type": "description",
                "total_found": len(results),
                "results": formatted_results
            }
            
            return json.dumps(response, ensure_ascii=False, indent=2)
            
        except Exception as e:
            return json.dumps({
                "search_type": "description",
                "total_found": 0,
                "results": [],
                "error": str(e)
            }, ensure_ascii=False, indent=2)

class HybridSearchTool(BaseTool):
    """
    메타데이터와 내용을 결합한 하이브리드 검색을 수행하는 Tool

    Attributes:
        name(str): Tool 이름
        description(str): Tool 설명
        hybrid_retriever: Vector DB 에서 description 과 메타데이터를 검색하는 Retriever
    """

    name: str = "hybrid_search"
    description: str = "메타데이터와 내용을 결합한 하이브리드 검색을 수행합니다. JSON 형식의 입력을 받습니다."
    
    hybrid_retriever: HybridRetriever

    def _run(self, query: str, n_results: int = 5, filters=None, 
             metadata_weight: float = 0.6, description_weight: float = 0.4) -> str:
        """
        filtermaker 의 결과값으로 Vector DB 에 검색하여 결과 반환하는 함수

        Args:
            query(str): filter_maker 로 만든 filter string
            n_results(int): 조회할 데이터 개수
            filters(dict): filter dictionary
            metadata_weight(float): 메타데이터 유사도 가중치
            description_weight(float): description 유사도 가중치
        
        Returns:
            str: Vector DB 조회 결과
                - search_type: 검색 대상
                - total_found: 검색 결과 개수
                - results: 검색 결과
                - error: 에러 메세지
        """

        try:
            
            filter_obj = None
            if filters:
                try:
                    filter_obj = MetadataFilters(**filters)
                except Exception as e:
                    print(f"[WARNING] 필터 생성 실패, 필터 없이 진행: {e}")
            
            results = self.hybrid_retriever.search(
                query=query,
                n_results=n_results,
                filters=filter_obj,
                metadata_weight=metadata_weight,
                description_weight=description_weight
            )
            
            print(f"[DEBUG] HybridSearch 결과 개수: {len(results)}")
            
            formatted_results = [
                {
                    "title": r.metadata.get("title", "제목 없음"),
                    "author": r.metadata.get("author", "저자 미상"),
                    "price": r.metadata.get("priceSales", "가격 정보 없음"),
                    "category": r.metadata.get("category", "카테고리 없음"),
                    "pub_date": r.metadata.get("pubDate", "출간일 없음"),
                    "description": r.content[:150] + "..." if len(r.content) > 150 else r.content,
                    "score": round(r.score, 3),
                    "search_type": r.search_type,
                    "isbn": r.metadata.get("isbn", "")
                } for r in results
            ]
            
            return json.dumps({
                "search_type": "hybrid", 
                "total_found": len(formatted_results), 
                "results": formatted_results
            }, ensure_ascii=False, indent=2)
            
        except Exception as e:
            error_msg = f"하이브리드 검색 실패: {str(e)}"
            print(f"[ERROR] {error_msg}")
            return json.dumps({"error": error_msg, "search_type": "hybrid"}, ensure_ascii=False)
        
