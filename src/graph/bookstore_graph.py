from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from src.graph.state.graph_state import GraphState
from src.graph.node.book_search_node import SearchNode
from src.graph.node.rdb_node import RdbNode
from src.graph.node.response_node import ResponseNode
from src.config.logger_config import Logger


class BookstoreGraph:
    """
    LangGraph 정의 클래스

    Attributes:
        graph: LangGraph 객체
        logger: 로깅 객체
    """

    def __init__(self, tools: dict, llm, chroma_manager):
        """
        LangGraph 초기화 함수

        생성한 노드:
            - 키워드 매핑
            - NL2SQL
            - RDB 조회
            - 알라딘 API 조회
            - Vector DB 조회
            - 최종 답변 생성
            - 병렬 실행

        Args:
            tools(dict): 사용할 Tool들
            llm(BaseLanguageModel): LLM 모델 객체
            chroma_manager: Chroma DB Client 객체
        """
        
        self.graph = StateGraph(GraphState)
        self.logger = Logger.get()
        
        # p_nodes = RdbNode(tools=tools)
        s_nodes = SearchNode(llm=llm, chroma_manager=chroma_manager)
        r_nodes = ResponseNode(final_response_tool=tools["FinalResponseTool"])
        
        # self.graph.add_node("mapping", p_nodes.keyword_mapping_node)
        # self.graph.add_node("nl2sql", p_nodes.nl2sql_node)
        # self.graph.add_node("execQuery", p_nodes.execute_query_node)
        self.graph.add_node("rdbSubGraph", self.rdb_sub_graph(tools).compile())
        self.graph.add_node("aladinSearch", s_nodes.aladin_search_node)
        self.graph.add_node("retrieverSearch", s_nodes.retriever_search_node)
        self.graph.add_node("formatResponse", r_nodes.format_final_response_node)
        self.graph.add_node("parallel", lambda state: state)
        
    def compile(self) -> CompiledStateGraph:
        """
        노드간 관계 정의 후 LangGraph 컴파일 함수

        Returns:
            LangGraph 실행 객체
        """

        self.graph.set_entry_point("parallel")

        self.graph.add_conditional_edges("parallel", self.parallel)

        # mapping → nl2sql → execQuery → formatResponse
        # self.graph.add_edge("mapping", "nl2sql")
        # self.graph.add_edge("nl2sql", "execQuery")
        # self.graph.add_edge("execQuery", "formatResponse")

        self.graph.add_edge("rdbSubGraph", "formatResponse")

        # retrieverSearch → formatResponse
        self.graph.add_edge("retrieverSearch", "formatResponse")

        # aladinSearch → formatResponse
        self.graph.add_edge("aladinSearch", "formatResponse")

        # formatResponse → END
        self.graph.add_edge("formatResponse", END)

        return self.graph.compile()
    
    def parallel(self, state: GraphState) -> list:
        """
        병렬 실행 정의 함수

        Args:
            state(GraphState): 사용하지 않지만 노드 정의에 필요

        Returns:
            list: 병렬 실행할 노드 이름 리스트
        """

        return ["rdbSubGraph", "aladinSearch", "retrieverSearch"]
    
    def rdb_sub_graph(self, tools):
        query_graph = StateGraph(GraphState)
        p_nodes = RdbNode(tools=tools)
        query_graph.add_node("mapping", p_nodes.keyword_mapping_node)
        query_graph.add_node("nl2sql", p_nodes.nl2sql_node)
        query_graph.add_node("execQuery", p_nodes.execute_query_node)

        query_graph.add_edge("mapping", "nl2sql")
        query_graph.add_edge("nl2sql", "execQuery")
        query_graph.set_entry_point("mapping")
        query_graph.set_finish_point("execQuery")

        return query_graph

