from langgraph.graph import StateGraph, END
import asyncio

from src.schema.graph_state import GraphState
from src.tools.book_search_node import SearchNode
from tools.rdb_node import RdbNode
from src.tools.response_node import ResponseNode
from src.config.logger_config import Logger
from src.retriever.simple_chromadb_retriever import SimpleChromaDBRetriever


class BookstoreGraph:

    def __init__(self, tools: dict, llm, chroma_manager):
        self.graph = StateGraph(GraphState)
        self.logger = Logger.get()
        retriever = SimpleChromaDBRetriever(collection_name="column_mapping")
        
        self.p_nodes = RdbNode(tools=tools, retriever=retriever)
        self.s_nodes = SearchNode(llm=llm, chroma_manager=chroma_manager)
        r_nodes = ResponseNode()
        
        self.graph.add_node("mapping", self.p_nodes.keyword_mapping_node)
        self.graph.add_node("nl2sql", self.p_nodes.nl2sql_node)
        self.graph.add_node("execQuery", self.p_nodes.execute_query_node)
        self.graph.add_node("aladinSearch", self.s_nodes.aladin_search_node)
        self.graph.add_node("retrieverSearch", self.s_nodes.retriever_search_node)
        self.graph.add_node("formatResponse", r_nodes.format_final_response_node)
        self.graph.add_node("parellel", lambda state: state)
        
    def compile(self):
        self.graph.set_entry_point("parellel")

        self.graph.add_conditional_edges("parellel", self.parallel)
        
        self.graph.add_edge("mapping", "nl2sql")
        self.graph.add_edge("nl2sql", "execQuery")
        self.graph.add_edge("execQuery", "formatResponse")
        
        self.graph.add_edge(["execQuery", "retrieverSearch", "aladinSearch"], "formatResponse")
        self.graph.add_edge("formatResponse", END)

        return self.graph.compile()
    
    def parallel(self, state: GraphState) -> list:
        return ["mapping", "aladinSearch", "retrieverSearch"]
        
    # def loop_controller_node(self, state: GraphState) -> GraphState:
    #     if state["retry"]:
    #         new_state = {**state, "loop_decision": "classify"}
    #     else:
    #         new_state = {**state, "loop_decision": "END"}

    #     return cast(GraphState, new_state)

