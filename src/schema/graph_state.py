from typing import List, TypedDict, Dict, Any


class GraphState(TypedDict):
    original_input: str
    split_questions: List[str]
    question_idx: int
    task_types: List[str]
    table_columns: List[List[str]]
    sql_queries: List[str]
    query_results: List[str]
    results: List[str]
    retry: bool
    loop_decision: str
    current_question_idx: int
    vector_result: List[str] 
    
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
        split_questions=[],
        question_idx=0,
        task_types=[],
        table_columns=[],
        sql_queries=[],
        query_results=[],
        results=[],
        retry=False,
        loop_decision="",
        current_question_idx=0,
        vector_result=[],
        retriever_result = {},
        aladin_result = {},
        final_response = "",
        has_books = False,
        error_message = "",
        start_time = 0.0,
        execution_times = {}
    )

