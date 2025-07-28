from typing import List, TypedDict, Dict, Any


class GraphState(TypedDict):
    original_input: str
    question_idx: int
    task_types: str
    table_columns: List[str]
    sql_queries: str
    query_results: str
    results_log: List[str]
    retry: bool
    loop_decision: str
    current_question_idx: int
    vector_result: str
    
    retriever_result: Dict[str, Any]
    aladin_result: Dict[str, Any]
    final_response: str
    has_books: bool
    error_message: str
    start_time: float
    execution_times: Dict[str, float]

def create_initial_state(original_input: str) -> GraphState:
    return GraphState(
        original_input=original_input,
        question_idx=0,
        task_types="",
        table_columns=[],
        sql_queries="",
        query_results="",
        results_log=[],
        retry=False,
        loop_decision="",
        current_question_idx=0,
        vector_result="",
        retriever_result = {},
        aladin_result = {},
        final_response = "",
        has_books = False,
        error_message = "",
        start_time = 0.0,
        execution_times = {}
    )

