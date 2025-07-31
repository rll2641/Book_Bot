from langchain.tools import Tool
from langchain_core.tools import BaseTool, StructuredTool
from typing import List
from langchain.base_language import BaseLanguageModel

from src.util.prompt_from_db import create_prompt
from src.db.rdb.db_pool import DBPool


def make_final_response_tool(llm: BaseLanguageModel) -> BaseTool:
    """
    최종 응답을 생성하는 Tool을 생성하는 closure 함수
    
    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: 재질문 여부 결정 Tool
    """

    def final_response_tool(question, aladin_result, vector_result, rdb_result) -> object:
        """
        최종 응답을 생성하는 Tool

        Args:
            input(str): 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        prompt = create_prompt(template_name="final_response")
        chain = prompt | llm

        return chain.invoke({"question": question,
                             "aladin_result": aladin_result,
                             "vector_result": vector_result,
                             "rdb_result": rdb_result})
    
    return StructuredTool.from_function(
        name="FinalResponseTool",
        func=final_response_tool,
        description="최종 응답을 생성합니다."
    )


def make_decide_requestion_tool(llm: BaseLanguageModel) -> BaseTool:
    """
    재질문 여부를 결정하는 Tool을 생성하는 closure 함수
    
    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: 재질문 여부 결정 Tool
    """

    def decide_requestion_tool(input: str) -> object:
        """
        재질문 여부 결정하는 Tool

        Args:
            input(str): 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        prompt = create_prompt(template_name="requestion_decision")
        chain = prompt | llm

        return chain.invoke({"question": input})
    
    return Tool(
        name="DecideRequestionTool",
        func=decide_requestion_tool,
        description="재질문 여부를 결정합니다."
    )


def make_generate_requestion_tool(llm) -> BaseTool:
    """
    재질문 응답을 생성하는 Tool을 생성하는 closure 함수

    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: 재질문 응답 생성 Tool
    """

    def generate_requestion_tool(input: str) -> object:
        """
        재질문 응답을 생성하는 Tool

        Args:
            input(str): 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        prompt = create_prompt(template_name="requestion")
        chain = prompt | llm

        return chain.invoke({"question": input})
    
    return Tool(
        name="GenerateRequestionTool",
        func=generate_requestion_tool,
        description="재질문 응답을 생성합니다."
    )
    

def make_split_question_tool(llm) -> BaseTool:
    """
    질문 분리하는 Tool을 생성하는 closure 함수

    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: 질문 분리 Tool
    """

    def split_question_tool(input: str) -> object:
        """
        질문 분리하는 Tool

        Args:
            input(str): 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        print(f"1: {input}")
        prompt = create_prompt(template_name="question_split")

        chain = prompt | llm

        return chain.invoke({"question": input})
    
    return Tool(
        name="SplitQuestionTool",
        func=split_question_tool,
        description="복합 질문을 개별 질문으로 나눕니다."
    )


def make_classify_task_tool(llm) -> BaseTool:
    """
    질문 의도를 파악하는 Tool을 생성하는 closure 함수

    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: 질문 의도 파악 Tool
    """

    def classify_task_tool(input: str) -> object:
        """
        질문 의도를 파악하는 Tool

        Args:
            input(str): 분리된 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        print(f"2: {input}")
        prompt = create_prompt(template_name="select_task")

        chain = prompt | llm
        return chain.invoke({"question": input})
    
    return Tool(
        name="ClassifyTaskTool",
        func=classify_task_tool,
        description="질문이 RDB 조회, VectorDB 조회, 의도 파악 불가 중 어떤 작업인지 분류합니다."
    )


def make_sql_query_tool(llm) -> BaseTool:
    """
    질문에서 해당되는 단어를 컬럼명으로 변경하여 재작성하는 Tool을 생성하는 closure 함수

    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: SQL 생성 Tool
    """

    def sql_query_tool(question: str) -> object:
        """
        질문에서 해당되는 단어를 컬럼명으로 변경하여 재작성하는 Tool

        Args:
            question(str): 분리된 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        print(f"3: {question}")
        prompt = create_prompt(template_name="column_mapping")
        chain = prompt | llm
        return chain.invoke({"question": question})
    
    return StructuredTool.from_function(
        name="SqlQueryTool",
        func=sql_query_tool,
        description="질문을 통해 사용가능한 데이터베이스 컬럼명을 선택합니다."
    )


# Tool 4: SQL 생성
def make_generate_sql_tool(llm) -> BaseTool:
    """
    SQL 생성하는 Tool을 생성하는 closure 함수

    Args:
        llm(BaseLanguageModel): LLM 모델 객체

    Returns:
        BaseTool: SQL 생성 Tool
    """

    def generate_sql_tool(question: str, table_columns: List[str]) -> object:
        """
        SQL 생성하는 Tool

        Args:
            question(str): 분리, 재작성된 사용자 질문

        Returns:
            object: Langchain 결과 객체(AIMessage)
        """

        print(f"4: {table_columns}")
        prompt = create_prompt(template_name="create_sql")

        chain = prompt | llm
        return chain.invoke({"question": question,
                             "mapped_columns": table_columns})
        
    return StructuredTool.from_function(
        name="GenerateSqlTool",
        func=generate_sql_tool,
        description="질문과 컬럼을 받아 MySQL Query 를 생성합니다."
    )


def run_sql_tool(sql_query: str) -> str:
    """
    SQL 실행하는 Tool

    Args:
        sql_query(str): SQL

    Returns:
        str: SQL 실행 결과
    """

    db = DBPool()
    if db is not None:
        conn = db.get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(sql_query)
        results = cursor.fetchall()

        cursor.close()
        conn.close()
        return results
    else:
        return "No DB connection"


def preprocess_user_input(user_input: str) -> dict:
    bad_words = ["씨발", "ㅅㅂ", "좆", "fuck", "shit"]
    is_abusive = any(word in user_input.lower() for word in bad_words)
    book_keywords = ["책", "도서", "추천", "작가", "출판", "요약", "줄거리", "스토리", "소설"]
    is_off_topic = not any(kw in user_input for kw in book_keywords)
    return {
        "is_abusive": is_abusive,
        "is_off_topic": is_off_topic,
        "is_spam": False  # 추후 구현 (ex. Redis로 최근 질문 캐시)
}

