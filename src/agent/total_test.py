from typing import Dict, Any
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from src.agent.retriever_agent import RetrieverAgent
from src.agent.aladin_agent import AladinAgent
from src.db.chroma_manager import ChromaDBManager
from src.config.logger_config import Logger
from dotenv import load_dotenv

load_dotenv()

class SearchState(TypedDict):

    user_query: str
    retriever_result: Dict[str, Any]
    aladin_result: Dict[str, Any]
    final_response: str
    has_books: bool
    error_message: str

class SimpleBookSearchGraph:
    
    def __init__(self, chroma_manager: ChromaDBManager):
        self.logger = Logger.get()
        
        self.retriever_agent = RetrieverAgent(chroma_manager)
        self.aladin_agent = AladinAgent()
        
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
    
    def _build_workflow(self) -> StateGraph:
        
        workflow = StateGraph(SearchState)
        
        workflow.add_node("retriever_search", self._retriever_search_node)
        workflow.add_node("check_results", self._check_results_node)
        workflow.add_node("aladin_search", self._aladin_search_node)
        workflow.add_node("format_final_response", self._format_final_response_node)
        
        workflow.set_entry_point("retriever_search")
        workflow.add_edge("retriever_search", "check_results")
        
        # 조건부 분기: 책이 있으면 종료, 없으면 알라딘 검색
        workflow.add_conditional_edges(
            "check_results",
            self._should_use_aladin,
            {
                "has_books": "format_final_response",
                "no_books": "aladin_search"
            }
        )
        
        workflow.add_edge("aladin_search", "format_final_response")
        workflow.add_edge("format_final_response", END)
        
        return workflow
    
    # 벡터 DB 검색 노드
    def _retriever_search_node(self, state: SearchState) -> Dict[str, Any]:

        try:
            self.logger.info(f"🔍 벡터 DB 검색 시작: {state['user_query']}")
            
            retriever_result = self.retriever_agent.search(state["user_query"])
            
            self.logger.info(f"벡터 DB 검색 완료: {'성공' if retriever_result['success'] else '실패'}")
            
            return {
                "retriever_result": retriever_result
            }
            
        except Exception as e:
            self.logger.error(f"벡터 DB 검색 중 오류: {str(e)}")
            return {
                "retriever_result": {
                    "success": False,
                    "error": str(e),
                    "response": "벡터 DB 검색 실패"
                },
                "error_message": str(e)
            }
    
    # 검색 결과 확인 노드    
    def _check_results_node(self, state: SearchState) -> Dict[str, Any]:

        retriever_result = state["retriever_result"]
        
        if not retriever_result.get("success", False):
            self.logger.info("❌ 벡터 DB 검색 실패 - 알라딘 API로 전환")
            return {"has_books": False}
        
        response = retriever_result.get("response", "")
        
        has_book_indicators = [
            "제목" in response,
            "저자" in response,
            "출판" in response,
            "ISBN" in response,
            "가격" in response,
            len(response) > 100,
            "검색 결과" in response and "찾지 못했습니다" not in response,
            "권 발견" in response
        ]
        
        no_book_indicators = [
            "찾지 못했습니다" in response,
            "검색 결과가 없습니다" in response,
            "관련 도서를 찾을 수 없습니다" in response,
            "데이터베이스에 없음" in response,
            "0권" in response
        ]
        
        if any(no_book_indicators):
            self.logger.info("📖 벡터 DB에 관련 도서 없음 - 알라딘 API로 전환")
            return {"has_books": False}
        
        book_score = sum(has_book_indicators)
        has_books = book_score >= 2
        
        self.logger.info(f"📊 벡터 DB 결과 평가: {'충분함' if has_books else '불충분'} (점수: {book_score}/8)")
        
        return {"has_books": has_books}
    
    def _should_use_aladin(self, state: SearchState) -> str:

        return "has_books" if state["has_books"] else "no_books"
    
    def _aladin_search_node(self, state: SearchState) -> Dict[str, Any]:
        
        try:
            self.logger.info(f"🌐 알라딘 API 검색 시작: {state['user_query']}")
            
            aladin_result = self.aladin_agent.search(state["user_query"])
            
            self.logger.info(f"알라딘 API 검색 완료: {'성공' if aladin_result['success'] else '실패'}")
            
            return {
                "aladin_result": aladin_result
            }
            
        except Exception as e:
            self.logger.error(f"알라딘 API 검색 중 오류: {str(e)}")
            return {
                "aladin_result": {
                    "success": False,
                    "error": str(e),
                    "response": "알라딘 API 검색 실패"
                },
                "error_message": state.get("error_message", "") + f"; API 오류: {str(e)}"
            }
    
    def _format_final_response_node(self, state: SearchState) -> Dict[str, Any]:
        
        final_response = self._create_final_response(
            state["user_query"],
            state.get("retriever_result", {}),
            state.get("aladin_result", {}),
            state["has_books"]
        )
        
        return {"final_response": final_response}
    
    def _create_final_response(self, 
                             query: str, 
                             retriever_result: Dict[str, Any], 
                             aladin_result: Dict[str, Any],
                             has_books: bool) -> str:
        """최종 응답 생성"""
        
        response_parts = []
        
        response_parts.append(f"📚 '{query}'에 대한 검색 결과\n")
        response_parts.append("=" * 50 + "\n")
        
        if has_books:

            response_parts.append("🎯 **내부 데이터베이스에서 관련 도서를 찾았습니다!**\n\n")
            if retriever_result and retriever_result.get("success"):
                response_parts.append(retriever_result["response"])
            response_parts.append(f"\n📍 **검색 소스**: 내부 데이터베이스")
            
        else:

            response_parts.append("🔍 **내부 데이터베이스에서 찾지 못했습니다.**\n")
            response_parts.append("🌐 **알라딘 API에서 최신 도서 정보를 검색했습니다:**\n\n")
            
            if aladin_result and aladin_result.get("success"):
                response_parts.append(aladin_result["response"])
                response_parts.append(f"\n📍 **검색 소스**: 알라딘 API (최신 정보)")
            else:
                response_parts.append("❌ 죄송합니다. 어떤 검색 방법으로도 관련 도서를 찾을 수 없었습니다.\n")
                response_parts.append("💡 **다른 키워드로 다시 시도해보세요.**")
        
        response_parts.append("\n\n" + "-" * 50)
        response_parts.append("\n💡 **도움말**: 더 구체적인 검색을 원하시면 저자명, 출판사, 또는 구체적인 주제어를 사용해보세요!")
        
        return "".join(response_parts)
    
    def search(self, user_query: str) -> Dict[str, Any]:
        """통합 검색 실행"""
        try:
            self.logger.info(f"🚀 간단한 랭그래프 검색 시작: {user_query}")
            
            initial_state = SearchState(
                user_query=user_query,
                retriever_result={},
                aladin_result={},
                final_response="",
                has_books=False,
                error_message=""
            )
            
            final_state = self.app.invoke(initial_state)
            
            sources_used = []
            if final_state.get("retriever_result", {}).get("success"):
                sources_used.append("internal_database")
            if final_state.get("aladin_result", {}).get("success"):
                sources_used.append("aladin_api")
            
            return {
                "success": True,
                "query": user_query,
                "response": final_state["final_response"],
                "sources_used": sources_used,
                "retriever_used": bool(final_state.get("retriever_result", {}).get("success")),
                "aladin_used": bool(final_state.get("aladin_result", {}).get("success")),
                "workflow_path": "retriever_first" if final_state["has_books"] else "retriever_then_aladin"
            }
            
        except Exception as e:
            self.logger.error(f"랭그래프 실행 중 치명적 오류: {str(e)}")
            return {
                "success": False,
                "query": user_query,
                "error": str(e),
                "response": "죄송합니다. 검색 시스템에 오류가 발생했습니다. 관리자에게 문의해주세요."
            }
    
    def get_workflow_info(self) -> Dict[str, Any]:
        return {
            "workflow_type": "simple_retriever_aladin",
            "nodes": ["retriever_search", "check_results", "aladin_search", "format_final_response"],
            "decision_points": ["check_results"],
            "endpoints": ["format_final_response"],
            "agents_used": ["RetrieverAgent", "AladinAgent"]
        }

def test_simple_graph():
    """간단한 테스트 함수 - 사용자 입력 방식"""
    
    try:
        chroma_manager = ChromaDBManager()
    except Exception as e:
        print(f"ChromaDB 초기화 실패: {e}")
        return
    
    search_graph = SimpleBookSearchGraph(chroma_manager)
    
    print("🚀 간단한 랭그래프 테스트 시작")
    print("=" * 50)
    print("📚 도서 검색 시스템에 오신 것을 환영합니다!")
    print("💡 'quit' 또는 'exit'를 입력하면 종료됩니다.")
    print("=" * 50)
    
    # 워크플로우 정보 출력
    workflow_info = search_graph.get_workflow_info()
    print(f"\n🔧 워크플로우 정보:")
    print(f"   - 타입: {workflow_info['workflow_type']}")
    print(f"   - 사용 에이전트: {', '.join(workflow_info['agents_used'])}")
    print(f"   - 노드 수: {len(workflow_info['nodes'])}개")
    
    while True:
        try:
            print(f"\n{'-'*50}")
            user_query = input("🔍 검색할 도서를 입력하세요: ").strip()
            
            # 종료 조건
            if user_query.lower() in ['quit', 'exit', '종료', 'q']:
                print("👋 도서 검색 시스템을 종료합니다. 감사합니다!")
                break
            
            # 빈 입력 처리
            if not user_query:
                print("❌ 검색어를 입력해주세요.")
                continue
            
            print(f"\n⏳ '{user_query}' 검색 중...")
            print("📍 1단계: 내부 데이터베이스 검색...")
            
            # 검색 실행
            result = search_graph.search(user_query)
            
            print(f"\n{'='*60}")
            print(f"📚 검색 결과")
            print('='*60)
            
            if result["success"]:
                print(f"✅ 검색 성공!")
                print(f"🛤️  워크플로우 경로: {result['workflow_path']}")
                print(f"🔧 사용된 소스: {', '.join(result['sources_used']) if result['sources_used'] else '없음'}")
                print(f"📖 벡터 DB 사용: {'✅' if result['retriever_used'] else '❌'}")
                print(f"🌐 알라딘 API 사용: {'✅' if result['aladin_used'] else '❌'}")
                print(f"\n📝 **검색 결과:**")
                print("-" * 40)
                print(result['response'])
            else:
                print(f"❌ 검색 실패")
                print(f"🔴 오류: {result.get('error', '알 수 없는 오류')}")
                print("💡 다른 키워드로 다시 시도해보세요.")
            
            # 계속할지 묻기
            print(f"\n{'='*60}")
            continue_search = input("🔄 다른 검색을 하시겠습니까? (y/n): ").strip().lower()
            if continue_search in ['n', 'no', '아니오', '아니', 'quit']:
                print("👋 도서 검색 시스템을 종료합니다. 감사합니다!")
                break
                
        except KeyboardInterrupt:
            print("\n\n👋 사용자가 검색을 중단했습니다. 프로그램을 종료합니다.")
            break
        except Exception as e:
            print(f"\n❌ 예상치 못한 오류가 발생했습니다: {str(e)}")
            print("💡 다시 시도해보시거나 프로그램을 재시작해주세요.")
            continue

if __name__ == "__main__":
    test_simple_graph()