from typing import List, TypedDict, Dict, Any


class GraphState(TypedDict, total=False):
    """
    LangGraph 상태 정의 클래스

    Attributes:
        original_input(str): 분리된 질문
        question_idx(int): 현재 노드가 이동한 위치
        task_types(str): 질문 의도
        table_columns(List[str]): 키워드와 매핑된 테이블의 컬럼들
        sql_queries(str): NL2SQL로 생성한 SQL
        query_results(str): SQL 실행 결과
        results_log(List[str]): 노드 실행 결과를 쌓는 리스트
        retry(bool): 재실행 여부
        loop_decision(str): 재실행할 노드 이름
        current_question_idx(int): 미사용. 분리된 질문 중 몇 번째 질문 실행 중인지
        vector_result(str): Vector DB 에서 키워드와 컬럼 유사도 측정한 결과
        retriever_result(Dict[str, Any]): Vector DB 에서 질문과 도서 데이터 유사도 측정한 결과
        aladin_result(Dict[str, Any]): 알라딘 API 에 질문에 대한 책 검색 결과
        final_response(str): 모든 응답을 종합한 최종 결과
        has_books(bool): 알라딘 API 가 아닌 곳에서 결과가 있는지 여부
        error_message(str): 에러 메세지
        start_time(float): 작업 시작 시간
    """
    
    original_input: str
    question_idx: int
    task_types: str
    table_columns: List[str]
    sql_queries: str
    query_results: List[str]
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

