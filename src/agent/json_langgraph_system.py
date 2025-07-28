import time
from typing import Dict, Any
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from src.agent.retriever_agent import RetrieverAgent
from src.agent.aladin_agent import AladinAgent
from src.db.chroma_manager import ChromaDBManager
from src.config.logger_config import Logger
from src.model.response_model import ApiResponse
from src.model.search_response_models import *
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

class SearchState(TypedDict):
    """검색 상태 관리"""
    user_query: str
    retriever_result: Dict[str, Any]
    aladin_result: Dict[str, Any]
    final_response: str
    has_books: bool
    error_message: str
    start_time: float
    execution_times: Dict[str, float]

class JsonBookSearchGraph:
    """JSON 응답을 위한 도서 검색 랭그래프"""
    
    def __init__(self, chroma_manager: ChromaDBManager):
        self.logger = Logger.get()
        
        # 에이전트들 초기화
        self.retriever_agent = RetrieverAgent(chroma_manager)
        self.aladin_agent = AladinAgent()
        
        # 통계 정보
        self.stats = {
            "total_searches": 0,
            "vector_db_hits": 0,
            "api_fallbacks": 0,
            "total_response_time": 0.0,
            "successful_searches": 0
        }
        
        # 워크플로우 구성
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
    
    def _build_workflow(self) -> StateGraph:
        """워크플로우 구성"""
        workflow = StateGraph(SearchState)
        
        # 노드들 추가
        workflow.add_node("retriever_search", self._retriever_search_node)
        workflow.add_node("check_results", self._check_results_node)
        workflow.add_node("aladin_search", self._aladin_search_node)
        workflow.add_node("format_final_response", self._format_final_response_node)
        
        # 워크플로우 연결
        workflow.set_entry_point("retriever_search")
        workflow.add_edge("retriever_search", "check_results")
        
        # 조건부 분기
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
    
    def _retriever_search_node(self, state: SearchState) -> Dict[str, Any]:
        """벡터 DB 검색 노드"""
        node_start_time = time.time()
        
        try:
            self.logger.info(f"🔍 벡터 DB 검색 시작: {state['user_query']}")
            
            retriever_result = self.retriever_agent.search(state["user_query"])
            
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
    
    def _aladin_search_node(self, state: SearchState) -> Dict[str, Any]:
        """알라딘 API 검색 노드"""
        node_start_time = time.time()
        
        try:
            self.logger.info(f"🌐 알라딘 API 검색 시작: {state['user_query']}")
            
            aladin_result = self.aladin_agent.search(state["user_query"])
            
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
    
    def _format_final_response_node(self, state: SearchState) -> Dict[str, Any]:
        """최종 응답 포맷팅 노드"""
        node_start_time = time.time()
        
        final_response = self._create_final_response(
            state["user_query"],
            state.get("retriever_result", {}),
            state.get("aladin_result", {}),
            state["has_books"]
        )
        
        execution_time = (time.time() - node_start_time) * 1000
        
        return {
            "final_response": final_response,
            "execution_times": {**state.get("execution_times", {}), "format_final_response": execution_time}
        }
    
    def _create_final_response(self, query: str, retriever_result: Dict[str, Any], 
                             aladin_result: Dict[str, Any], has_books: bool) -> str:
        """최종 응답 생성 (기존과 동일)"""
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
    
    def search(self, user_query: str) -> ApiResponse[BookSearchResult]:
        """통합 검색 실행 - JSON 응답"""
        start_time = time.time()
        
        try:
            self.logger.info(f"🚀 JSON 랭그래프 검색 시작: {user_query}")
            
            # 통계 업데이트
            self.stats["total_searches"] += 1
            
            # 초기 상태 설정
            initial_state = SearchState(
                user_query=user_query,
                retriever_result={},
                aladin_result={},
                final_response="",
                has_books=False,
                error_message="",
                start_time=start_time,
                execution_times={}
            )
            
            # 워크플로우 실행
            final_state = self.app.invoke(initial_state)
            
            # 실행 시간 계산
            total_execution_time = int((time.time() - start_time) * 1000)
            
            # 사용된 소스 확인
            sources_used = []
            retriever_success = final_state.get("retriever_result", {}).get("success", False)
            aladin_success = final_state.get("aladin_result", {}).get("success", False)
            
            if retriever_success:
                sources_used.append(SearchSource.INTERNAL_DATABASE)
                self.stats["vector_db_hits"] += 1
            if aladin_success:
                sources_used.append(SearchSource.ALADIN_API)
                self.stats["api_fallbacks"] += 1
            
            # 워크플로우 경로 결정
            workflow_path = WorkflowPath.RETRIEVER_FIRST if final_state["has_books"] else WorkflowPath.RETRIEVER_THEN_ALADIN
            
            # 실행된 노드 수 계산
            total_nodes_executed = len([k for k, v in final_state.get("execution_times", {}).items() if v > 0])
            
            # AgentResult 생성
            retriever_agent_result = None
            if final_state.get("retriever_result"):
                retriever_data = final_state["retriever_result"]
                retriever_agent_result = AgentResult(
                    success=retriever_data.get("success", False),
                    response=retriever_data.get("response", ""),
                    error=retriever_data.get("error"),
                    execution_time_ms=retriever_data.get("execution_time_ms"),
                    source="internal_database"
                )
            
            aladin_agent_result = None
            if final_state.get("aladin_result"):
                aladin_data = final_state["aladin_result"]
                aladin_agent_result = AgentResult(
                    success=aladin_data.get("success", False),
                    response=aladin_data.get("response", ""),
                    error=aladin_data.get("error"),
                    execution_time_ms=aladin_data.get("execution_time_ms"),
                    source="aladin_api"
                )
            
            # 메타데이터 생성
            metadata = SearchMetadata(
                workflow_path=workflow_path,
                sources_used=sources_used,
                retriever_used=retriever_success,
                aladin_used=aladin_success,
                execution_time_ms=total_execution_time,
                total_nodes_executed=total_nodes_executed
            )
            
            # 검색 결과 생성
            search_result = BookSearchResult(
                query=user_query,
                final_response=final_state["final_response"],
                metadata=metadata,
                retriever_result=retriever_agent_result,
                aladin_result=aladin_agent_result,
                workflow_info=self.get_workflow_info()
            )
            
            # 통계 업데이트
            self.stats["successful_searches"] += 1
            self.stats["total_response_time"] += total_execution_time
            
            return ApiResponse.success(
                content=search_result,
                message=f"검색이 완료되었습니다. ({total_execution_time}ms)"
            )
            
        except Exception as e:
            total_execution_time = int((time.time() - start_time) * 1000)
            self.logger.error(f"랭그래프 실행 중 치명적 오류: {str(e)}")
            
            # 에러 결과 생성
            error_metadata = SearchMetadata(
                workflow_path=WorkflowPath.ERROR,
                sources_used=[],
                retriever_used=False,
                aladin_used=False,
                execution_time_ms=total_execution_time,
                total_nodes_executed=0
            )
            
            error_result = BookSearchResult(
                query=user_query,
                final_response=f"검색 시스템에 오류가 발생했습니다: {str(e)}",
                metadata=error_metadata
            )
            
            return ApiResponse.error(
                message=f"검색 중 오류가 발생했습니다: {str(e)}",
                error_code="WORKFLOW_ERROR"
            )
    
    def get_workflow_info(self) -> WorkflowInfo:
        """워크플로우 정보 반환"""
        return WorkflowInfo(
            workflow_type="json_retriever_aladin",
            nodes=["retriever_search", "check_results", "aladin_search", "format_final_response"],
            decision_points=["check_results"],
            endpoints=["format_final_response"],
            agents_used=["RetrieverAgent", "AladinAgent"]
        )
    
    def get_health_status(self) -> ApiResponse[HealthStatus]:
        """시스템 건강 상태 반환"""
        try:
            # 각 컴포넌트 상태 확인 (실제 구현에서는 ping 테스트 등 수행)
            health_status = HealthStatus(
                vector_db_status="healthy",
                aladin_api_status="healthy", 
                workflow_engine_status="healthy",
                last_check=datetime.now()
            )
            
            return ApiResponse.success(
                content=health_status,
                message="시스템이 정상적으로 작동 중입니다."
            )
        except Exception as e:
            return ApiResponse.error(
                message=f"건강 상태 확인 중 오류: {str(e)}",
                error_code="HEALTH_CHECK_ERROR"
            )
    
    def get_statistics(self) -> ApiResponse[SearchStatistics]:
        """검색 통계 반환"""
        try:
            avg_response_time = (
                self.stats["total_response_time"] / self.stats["total_searches"] 
                if self.stats["total_searches"] > 0 else 0.0
            )
            
            success_rate = (
                self.stats["successful_searches"] / self.stats["total_searches"]
                if self.stats["total_searches"] > 0 else 0.0
            )
            
            statistics = SearchStatistics(
                total_searches=self.stats["total_searches"],
                vector_db_hits=self.stats["vector_db_hits"],
                api_fallbacks=self.stats["api_fallbacks"],
                average_response_time_ms=avg_response_time,
                success_rate=success_rate
            )
            
            return ApiResponse.success(
                content=statistics,
                message="통계 정보를 성공적으로 조회했습니다."
            )
        except Exception as e:
            return ApiResponse.error(
                message=f"통계 조회 중 오류: {str(e)}",
                error_code="STATISTICS_ERROR"
            )
    
    def get_system_info(self) -> ApiResponse[SystemInfo]:
        """전체 시스템 정보 반환"""
        try:
            health_response = self.get_health_status()
            stats_response = self.get_statistics()
            
            if health_response.status.value != "success" or stats_response.status.value != "success":
                return ApiResponse.error(
                    message="시스템 정보 조회 중 일부 오류 발생",
                    error_code="PARTIAL_SYSTEM_INFO_ERROR"
                )
            
            system_info = SystemInfo(
                version="1.0.0",
                workflow_info=self.get_workflow_info(),
                health_status=health_response.content,
                statistics=stats_response.content
            )
            
            return ApiResponse.success(
                content=system_info,
                message="시스템 정보를 성공적으로 조회했습니다."
            )
        except Exception as e:
            return ApiResponse.error(
                message=f"시스템 정보 조회 중 오류: {str(e)}",
                error_code="SYSTEM_INFO_ERROR"
            )