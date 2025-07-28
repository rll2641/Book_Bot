from src.config.logger_config import Logger
from src.agent.retriever_agent import RetrieverAgent
from src.agent.aladin_agent import AladinAgent
from src.schema.graph_state import GraphState
from typing import Dict, Any
import time

class SearchNode:
    
    def __init__(self, llm, chroma_manager):
        self.logger = Logger.get()
        self.retriever_agent = RetrieverAgent(chroma_manager=chroma_manager, llm=llm)
        self.aladin_agent = AladinAgent(llm=llm)
    
    def retriever_search_node(self, state: GraphState) -> Dict[str, Any]:
            """벡터 DB 검색 노드"""
            node_start_time = time.time()
            
            try:
                self.logger.info(f"🔍 벡터 DB 검색 시작: {state['original_input']}")
                
                retriever_result = self.retriever_agent.search(state["original_input"])
                
                execution_time = (time.time() - node_start_time) * 1000  # ms
                
                self.logger.info(f"벡터 DB 검색 완료: {'성공' if retriever_result['success'] else '실패'} ({execution_time:.1f}ms)")
                
                # 실행 시간 추가
                retriever_result["execution_time_ms"] = int(execution_time)
                
                return {
                    "retriever_result": retriever_result,
                    "execution_times": {**state.get("execution_times", {}), "retriever_search": execution_time}
                }
                
            except Exception as e:
                execution_time = (time.time() - node_start_time) * 1000
                self.logger.error(f"벡터 DB 검색 중 오류: {str(e)}")
                return {
                    "retriever_result": {
                        "success": False,
                        "error": str(e),
                        "response": "벡터 DB 검색 실패",
                        "execution_time_ms": int(execution_time)
                    },
                    "error_message": str(e),
                    "execution_times": {**state.get("execution_times", {}), "retriever_search": execution_time}
                }
    
    def check_results_node(self, state: GraphState) -> Dict[str, Any]:
        """검색 결과 확인 노드"""
        node_start_time = time.time()
        
        retriever_result = state["retriever_result"]
        
        if not retriever_result.get("success", False):
            self.logger.info("❌ 벡터 DB 검색 실패 - 알라딘 API로 전환")
            execution_time = (time.time() - node_start_time) * 1000
            return {
                "has_books": False,
                "execution_times": {**state.get("execution_times", {}), "check_results": execution_time}
            }
        
        response = retriever_result.get("response", "")
        
        # 판단 로직 (기존과 동일)
        has_book_indicators = [
            "제목" in response, "저자" in response, "출판" in response,
            "ISBN" in response, "가격" in response, len(response) > 100,
            "검색 결과" in response and "찾지 못했습니다" not in response,
            "권 발견" in response
        ]
        
        no_book_indicators = [
            "찾지 못했습니다" in response, "검색 결과가 없습니다" in response,
            "관련 도서를 찾을 수 없습니다" in response, "데이터베이스에 없음" in response,
            "0권" in response
        ]
        
        if any(no_book_indicators):
            self.logger.info("📖 벡터 DB에 관련 도서 없음 - 알라딘 API로 전환")
            has_books = False
        else:
            book_score = sum(has_book_indicators)
            has_books = book_score >= 2
            self.logger.info(f"📊 벡터 DB 결과 평가: {'충분함' if has_books else '불충분'} (점수: {book_score}/8)")
        
        execution_time = (time.time() - node_start_time) * 1000
        
        return {
            "has_books": has_books,
            "execution_times": {**state.get("execution_times", {}), "check_results": execution_time}
        }
    
    def aladin_search_node(self, state: GraphState) -> Dict[str, Any]:
        """알라딘 API 검색 노드"""
        node_start_time = time.time()
        
        try:
            self.logger.info(f"🌐 알라딘 API 검색 시작: {state['original_input']}")
            
            aladin_result = self.aladin_agent.search(state["original_input"])
            
            execution_time = (time.time() - node_start_time) * 1000
            
            self.logger.info(f"알라딘 API 검색 완료: {'성공' if aladin_result['success'] else '실패'} ({execution_time:.1f}ms)")
            
            # 실행 시간 추가
            aladin_result["execution_time_ms"] = int(execution_time)
            
            return {
                "aladin_result": aladin_result,
                "execution_times": {**state.get("execution_times", {}), "aladin_search": execution_time}
            }
            
        except Exception as e:
            execution_time = (time.time() - node_start_time) * 1000
            self.logger.error(f"알라딘 API 검색 중 오류: {str(e)}")
            return {
                "aladin_result": {
                    "success": False,
                    "error": str(e),
                    "response": "알라딘 API 검색 실패",
                    "execution_time_ms": int(execution_time)
                },
                "error_message": state.get("error_message", "") + f"; API 오류: {str(e)}",
                "execution_times": {**state.get("execution_times", {}), "aladin_search": execution_time}
            }