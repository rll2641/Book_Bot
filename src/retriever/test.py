import os
import json
from typing import Dict, Any, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from db.chroma_manager import ChromaDBManager  # 경로가 실제 프로젝트에 맞게 설정되어 있다고 가정
from src.retriever.chroma_retriever import MetadataRetriever, DescriptionRetriever, HybridRetriever # 경로가 실제 프로젝트에 맞게 설정되어 있다고 가정
from src.model.retriever_models import QueryAnalysis, SearchStrategy, MetadataFilters # 경로가 실제 프로젝트에 맞게 설정되어 있다고 가정
from src.prompt.prompt_template import BookSearchPrompts # 경로가 실제 프로젝트에 맞게 설정되어 있다고 가정
from src.config.logger_config import Logger # 경로가 실제 프로젝트에 맞게 설정되어 있다고 가정

# 환경변수 로드
load_dotenv()

# LangSmith 추적 비활성화
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_ENDPOINT"] = ""
os.environ["LANGCHAIN_API_KEY"] = ""

class BookSearchAgent:
    """간단한 도서 검색 에이전트"""
    
    # ... (기존 __init__, setup_analysis_chain, analyze_query, search, print_results 메서드는 그대로 유지) ...
    def __init__(self):
        # 환경변수 로드 및 API 키 확인
        load_dotenv()
        
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY가 설정되지 않았습니다.\n"
                "다음 중 하나의 방법으로 설정해주세요:\n"
                "1. .env 파일에 OPENAI_API_KEY=your_api_key_here 추가\n"
                "2. 환경변수로 설정: export OPENAI_API_KEY=your_api_key_here"
            )
        
        # 환경 설정
        self.logger = Logger.get()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # ChromaDB 매니저 초기화
        self.chroma_manager = ChromaDBManager(ssl=False, create_collections=False)
        
        # 리트리버 초기화
        self.metadata_retriever = MetadataRetriever(self.chroma_manager)
        self.description_retriever = DescriptionRetriever(self.chroma_manager)
        self.hybrid_retriever = HybridRetriever(self.chroma_manager)
        
        # 프롬프트 템플릿 로드
        self.prompts = BookSearchPrompts()
        self.query_analysis_template = self.prompts.templates["query_analysis"]
        
        # 쿼리 분석 체인 설정
        self.parser = PydanticOutputParser(pydantic_object=QueryAnalysis)
        self.setup_analysis_chain()
        
        self.logger.info("도서 검색 에이전트 초기화 완료")
    
    def setup_analysis_chain(self):
        """쿼리 분석 체인 설정"""
        prompt = ChatPromptTemplate.from_template(self.query_analysis_template.template)
        self.analysis_chain = prompt | self.llm | self.parser
    
    def analyze_query(self, user_query: str) -> QueryAnalysis:
        """사용자 쿼리 분석"""
        try:
            self.logger.info(f"쿼리 분석 시작: {user_query}")
            
            # LLM 호출 및 원시 응답 확인
            raw_response = self.analysis_chain.invoke({
                "user_query": user_query,
                "format_instructions": self.parser.get_format_instructions()
            })
            
            self.logger.info(f"LLM 원시 응답: {raw_response}")
            self.logger.info(f"응답 타입: {type(raw_response)}")
            
            # 응답이 올바른 타입인지 확인
            if not isinstance(raw_response, QueryAnalysis):
                self.logger.error(f"잘못된 응답 타입: {type(raw_response)}")
                raise ValueError(f"Expected QueryAnalysis, got {type(raw_response)}")
            
            self.logger.info(f"분석 완료 - 전략: {raw_response.search_strategy.retriever_type}")
            self.logger.info(f"선택 이유: {raw_response.search_strategy.reasoning}")
            
            # 각 필드 상세 로그
            self.logger.info(f"메타데이터 필터 존재: {raw_response.metadata_filters is not None}")
            if raw_response.metadata_filters:
                self.logger.info(f"필터 내용: {raw_response.metadata_filters.model_dump()}")
            
            return raw_response
            
        except Exception as e:
            self.logger.error(f"쿼리 분석 실패: {e}")
            self.logger.error(f"오류 타입: {type(e)}")
            import traceback
            self.logger.error(f"전체 스택트레이스: {traceback.format_exc()}")
            
            # 기본값 반환
            fallback_result = QueryAnalysis(
                search_strategy=SearchStrategy(
                    retriever_type="description",
                    reasoning="분석 실패로 기본 전략 사용"
                ),
                search_keywords=user_query
            )
            self.logger.info(f"Fallback 결과 반환: {fallback_result}")
            return fallback_result
    
    def search(self, user_query: str) -> Dict[str, Any]:
        """통합 검색 실행"""
        
        # 1단계: 쿼리 분석
        analysis = self.analyze_query(user_query)
        
        # 2단계: 전략에 따른 검색 실행
        self.logger.info(f"검색 전략: {analysis.search_strategy.retriever_type}")
        
        # 분석 결과 로그 추가
        self.logger.info(f"메타데이터 필터: {analysis.metadata_filters}")
        self.logger.info(f"검색 키워드: {analysis.search_keywords}")
        
        try:
            if analysis.search_strategy.retriever_type == "metadata":
                # metadata 검색 시도
                results = self.metadata_retriever.search(
                    query=analysis.search_keywords,
                    filters=analysis.metadata_filters,
                    n_results=analysis.n_results
                )
                
                # metadata 검색 결과가 없으면 hybrid로 fallback
                if not results:
                    self.logger.info("metadata 검색 결과 없음 - hybrid 검색으로 전환")
                    results = self.hybrid_retriever.search(
                        query=analysis.search_keywords,
                        filters=analysis.metadata_filters,
                        n_results=analysis.n_results
                    )
                    
            elif analysis.search_strategy.retriever_type == "description":
                results = self.description_retriever.search(
                    query=analysis.search_keywords,
                    n_results=analysis.n_results
                )
            else:  # hybrid
                results = self.hybrid_retriever.search(
                    query=analysis.search_keywords,
                    filters=analysis.metadata_filters,
                    n_results=analysis.n_results
                )
        except Exception as e:
            self.logger.error(f"검색 실행 중 오류: {e}")
            # 오류 발생시 hybrid 리트리버로 fallback
            self.logger.info("오류로 인한 fallback: hybrid 검색 수행")
            results = self.hybrid_retriever.search(
                query=analysis.search_keywords,
                filters=analysis.metadata_filters,
                n_results=analysis.n_results
            )
        
        # 3단계: 결과 정리
        formatted_results = []
        for result in results:
            formatted_result = {
                "title": result.metadata.get('title', '제목 없음'),
                "author": result.metadata.get('author', '저자 없음'),
                "price": result.metadata.get('priceSales', result.metadata.get('price', 0)),
                "category": result.metadata.get('category', '카테고리 없음'),
                "pub_date": result.metadata.get('pubDate', result.metadata.get('pub_date', '출간일 없음')),
                "isbn": result.metadata.get('isbn', ''),
                "content_preview": result.content[:100] + "..." if len(result.content) > 100 else result.content,
                "relevance_score": round(result.score, 3),
                "search_type": result.search_type
            }
            formatted_results.append(formatted_result)
        
        return {
            "query": user_query,
            "analysis": {
                "strategy": analysis.search_strategy.retriever_type,
                "reasoning": analysis.search_strategy.reasoning,
                "filters_applied": analysis.metadata_filters.model_dump() if analysis.metadata_filters else None,
                "search_keywords": analysis.search_keywords
            },
            "results": formatted_results,
            "total_results": len(formatted_results)
        }
    
    def print_results(self, search_results: Dict[str, Any]):
        """검색 결과 출력"""
        print(f"\n{'='*80}")
        print(f"🔍 검색 쿼리: {search_results['query']}")
        print(f"{'='*80}")
        
        # 분석 정보
        analysis = search_results['analysis']
        print(f"📊 분석 결과:")
        print(f"  - 선택된 전략: {analysis['strategy'].upper()}")
        print(f"  - 선택 이유: {analysis['reasoning']}")
        print(f"  - 검색 키워드: {analysis['search_keywords']}")
        
        if analysis['filters_applied']:
            print(f"  - 적용된 필터:")
            for key, value in analysis['filters_applied'].items():
                if value is not None:
                    print(f"    • {key}: {value}")
        
        # 검색 결과
        print(f"\n📚 검색 결과 ({search_results['total_results']}건):")
        print("-" * 80)
        
        for i, result in enumerate(search_results['results'], 1):
            print(f"{i}. 📖 {result['title']}")
            print(f"   👤 저자: {result['author']}")
            print(f"   💰 가격: {result['price']:,}원")
            print(f"   📂 카테고리: {result['category']}")
            print(f"   📅 출간일: {result['pub_date']}")
            print(f"   📝 내용: {result['content_preview']}")
            print(f"   ⭐ 유사도: {result['relevance_score']} ({result['search_type']})")
            print("-" * 80)

def append_result_to_json(result: Dict[str, Any], filepath: str):
    """검색 결과를 JSON 파일에 추가합니다. 파일이 없으면 새로 만듭니다."""
    
    # 기존 파일이 있으면 읽어오고, 없으면 새로운 리스트로 시작
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
    except FileNotFoundError:
        all_results = []
    except json.JSONDecodeError:
        all_results = []

    # 새로운 결과를 리스트에 추가
    all_results.append(result)

    # 전체 리스트를 다시 파일에 씀
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)
        print(f"✅ 현재 검색 결과가 '{filepath}' 파일에 추가되었습니다.")
    except Exception as e:
        print(f"❌ 파일 저장 실패: {e}")


def interactive_search_and_save():
    """대화형 검색 및 결과 저장 모드"""
    
    agent = BookSearchAgent()
    output_filename = "interactive_search_results.json"
    
    print("=" * 50)
    print("🔍 대화형 도서 검색 시스템 (결과 자동 저장)")
    print(f"💾 모든 검색 결과는 '{output_filename}'에 누적 저장됩니다.")
    print("💬 종료하려면 'quit' 또는 'exit'를 입력하세요.")
    print("=" * 50)
    
    while True:
        try:
            user_query = input("\n📝 검색할 내용을 입력하세요: ").strip()
            
            if user_query.lower() in ['quit', 'exit', '종료']:
                print("👋 검색을 종료합니다.")
                break
            
            if not user_query:
                print("❓ 검색어를 입력해주세요.")
                continue
            
            # 검색 실행
            results = agent.search(user_query)
            
            # 콘솔에 결과 출력
            agent.print_results(results)
            
            # JSON 파일에 결과 추가
            append_result_to_json(results, output_filename)
            
        except KeyboardInterrupt:
            print("\n👋 검색을 종료합니다.")
            break
        except Exception as e:
            print(f"❌ 오류 발생: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # 대화형 검색 및 저장 모드 실행
    interactive_search_and_save()
