from typing import Dict, Any
import time

from graph.state.graph_state import GraphState


class ResponseNode:
    """
    응답 노드 클래스

    Attributes:
        final_response_tool: 응답 생성 툴
    """

    def __init__(self, final_response_tool):
        self.final_response_tool = final_response_tool
    
    def format_final_response_node(self, state: GraphState) -> Dict[str, Any]:
        """최종 응답 포맷팅 노드""" 
               
        final_response = self.final_response_tool.invoke({
                        "question": state["original_input"],
                        "aladin_result": state["aladin_result"],
                        "vector_result": state["retriever_result"],
                        "rdb_result": state["query_results"]
                        })
        
        print("\n\n\n\n\n")
        print("===================================final===================================")
        final_response.pretty_print()
        print("\n\n\n\n\n")
        
        return {
            "final_response": final_response
        }
    
    