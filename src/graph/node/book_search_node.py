from typing import Dict, Any
import time

from src.config.logger_config import Logger
from src.agent.retriever_agent import RetrieverAgent
from src.agent.aladin_agent import AladinAgent
from src.graph.state.graph_state import GraphState


class SearchNode:
    """
    Vector DB 에서 책 유사도 검색하는 노드 클래스

    Attributes:
        logger: 로깅 객체
        retriever_agnet: Chroma DB 에 검색할 retriever 객체
        aladin_agent: 알라딘 API 에 검색하는 객체
    """
    
    def __init__(self, llm, chroma_manager):
        self.logger = Logger.get()
        self.retriever_agent = RetrieverAgent(chroma_manager=chroma_manager, llm=llm)
        self.aladin_agent = AladinAgent(llm=llm)
    
    async def retriever_search_node(self, state: GraphState) -> Dict[str, Any]:
            """
            벡터 DB 검색 노드

            Args:
                state(GraphState): 전달받은 그래프 상태
            
            Returns:
                Dict[str, Any]: 그래프 상태 객체로 전달
                    - retriever_result(dict):
                        - success(bool): 성공 여부
                        - query(str): 분리된 사용자 질문
                        - response: Agent 호출 결과값(AIMessage...)
                        - chat_history(list(BaseMessage)): 메모리에 저장된 Agent 대화 기록
                        - execution_time_ms: 실행 시간 (밀리초)
                        - error: 에러 메세지
                    - execution_times: 실행 시간 (밀리초)
                    - error_message: 에러 메세지
            """
            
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
                    "error_message": str(e)
                }
    
    async def aladin_search_node(self, state: GraphState) -> Dict[str, Any]:
        """
        알라딘 API 검색 노드

        Args:
            state(GraphState): 전달받은 그래프 상태
        
        Returns:
            Dict[str, Any]: 그래프 상태 객체로 전달
                - aladin_result(dict):
                    - success(bool): 성공 여부
                    - query(str): 분리된 사용자 질문
                    - response: Agent 호출 결과값(AIMessage...)
                    - chat_history(list(BaseMessage)): 메모리에 저장된 Agent 대화 기록
                    - execution_time_ms: 실행 시간 (밀리초)
                    - error: 에러 메세지
                    - source: "aladin_api" 로 고정값
                - execution_times: 실행 시간 (밀리초)
                - error_message: 에러 메세지
        """

        node_start_time = time.time()
        
        try:
            self.logger.info(f"🌐 알라딘 API 검색 시작: {state['original_input']}")
            
            aladin_result = self.aladin_agent.search(state["original_input"])
            
            execution_time = (time.time() - node_start_time) * 1000
            
            self.logger.info(f"알라딘 API 검색 완료: {'성공' if aladin_result['success'] else '실패'} ({execution_time:.1f}ms)")
            
            # 실행 시간 추가
            aladin_result["execution_time_ms"] = int(execution_time)
            
            return {
                "aladin_result": [aladin_result],
                "execution_times": {**state.get("execution_times", {}), "aladin_search": execution_time}
            }
            
        except Exception as e:
            execution_time = (time.time() - node_start_time) * 1000
            self.logger.error(f"알라딘 API 검색 중 오류: {str(e)}")
            return {
                "aladin_result": [{
                    "success": False,
                    "error": str(e),
                    "response": "알라딘 API 검색 실패",
                    "execution_time_ms": int(execution_time)
                }],
                "error_message": state.get("error_message", "") + f"; API 오류: {str(e)}"
            }