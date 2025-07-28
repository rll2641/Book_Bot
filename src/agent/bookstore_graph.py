from typing import cast
from langgraph.graph import StateGraph, END
from src.schema.graph_state import GraphState
from src.tools.book_search_node import *
from src.tools.preprocessing_node import *
from src.tools.response_node import *
import json

# from retriever.retriever import SimpleChromaDBRetriever

class BookstoreGraph:

    def __init__(self, tools: dict):
        self.graph = StateGraph(GraphState)
        self.logger = Logger.get()
        # self.retriever = SimpleChromaDBRetriever(collection_name="column_mapping")
        
        p_nodes = PreprocessingNode(tools=tools)
        s_nodes = SearchNode()
        r_nodes = ResponseNode()
        
        self.graph.add_node("split", p_nodes.split_question_node)
        self.graph.add_node("classify", p_nodes.classify_task_node)
        self.graph.add_node("mapping", p_nodes.keyword_mapping_node)
        self.graph.add_node("nl2sql", p_nodes.nl2sql_node)
        self.graph.add_node("execQuery", p_nodes.execute_query_node)
        self.graph.add_node("loopController", self.loop_controller_node)
        self.graph.add_node("selectVectorDB", p_nodes.select_vectorDB)
        
        self.graph.add_node("aladinSearch", s_nodes.aladin_search_node)
        self.graph.add_node("checkResult", s_nodes.check_results_node)
        self.graph.add_node("retrieverSearch", s_nodes.retriever_search_node)
        self.graph.add_node("formatResponse", r_nodes.format_final_response_node)
        self.graph.add_node("createResponse", r_nodes.create_final_response)
        # self.graph.add_node("intentCondition", self.intent_condition)
        
    def compile(self):
        self.graph.set_entry_point("split")

        self.graph.add_edge("split", "classify")
        self.graph.add_edge("classify", "intentCondition")
        # self.graph.add_edge("intentCondition", "selectVectorDB")
        # self.graph.add_edge("intentCondition", "retrieverSearch")
        
        self.graph.add_edge("selectVectorDB", "mapping")
        self.graph.add_edge("mapping", "nl2sql")
        self.graph.add_edge("nl2sql", "execQuery")
        self.graph.add_edge("execQuery", "format_final_response")
        
        self.graph.add_edge("retrieverSearch", "checkResult")

        self.graph.add_edge("aladin_search", "format_final_response")
        self.graph.add_edge("format_final_response", "loopController")
        
        self.graph.add_conditional_edges(
            "intentCondition",
            lambda state: state["loop_decision"],
            {
                "RDB 조회": "mapping",
                "Vector DB 조회": "retrieverSearch",
                "의도 파악 불가": END
            }
        )
        
        self.graph.add_conditional_edges(
            "check_results",
            self._should_use_aladin,
            {
                "has_books": "format_final_response",
                "no_books": "aladin_search"
            }
        )

        self.graph.add_conditional_edges(
            "loopController",
            lambda state: state["loop_decision"],
            {
                "classify": "classify",
                "END": END
            }
        )

        return self.graph.compile()
    
    def intent_condition(self, state: GraphState) -> GraphState:
        current_question_idx = state["current_question_idx"]
        task_type = state["task_types"][current_question_idx]

        new_state = {**state, "loop_decision": task_type}

        print("[intent condition]", json.dumps(new_state, indent=2, ensure_ascii=False))
        return cast(GraphState, new_state)
        
    def loop_controller_node(self, state: GraphState) -> GraphState:
        if state["retry"]:
            new_state = {**state, "loop_decision": "classify"}
        elif self._is_done(state):
            new_state = {**state, "loop_decision": "END"}
        else:
            idx = state["question_idx"]
            current_question_idx = state["current_question_idx"]
            new_state = {
                **state,
                "question_idx": idx + 1,
                "current_question_idx": current_question_idx + 1,
                "loop_decision": "classify",
                "results": state["results"] + [f"{idx}: Loop{current_question_idx} 완료"]
            }
        print("[loop_controller]", json.dumps(new_state, indent=2, ensure_ascii=False))
        return cast(GraphState, new_state)

    def _check_results_node(self, state: GraphState) -> Dict[str, Any]:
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

    def _is_done(self, state: GraphState) -> bool:
        return state["current_question_idx"] + 1 >= len(state["split_questions"])
    
    def _should_use_aladin(self, state: GraphState) -> str:
        """알라딘 API 사용 여부 결정"""
        return "has_books" if state["has_books"] else "no_books"