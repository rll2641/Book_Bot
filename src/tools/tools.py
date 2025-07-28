from langchain.tools import Tool
from langchain_core.tools import BaseTool, StructuredTool
from typing import Any, List
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

from src.prompt.prompt_from_db import create_prompt
from src.db.db_pool import DBPool

# Tool 1: 질문 분리
def make_split_question_tool(llm) -> BaseTool:
    def split_question_tool(input: str) -> str:
        print(f"1: {input}")
        prompt = create_prompt(template_name="query_analysis")

        chain = LLMChain(llm=llm, prompt=prompt)
        print(prompt.format(question=input))
        return chain.invoke({"question": input})
    
    return Tool(
        name="SplitQuestionTool",
        func=split_question_tool,
        description="복합 질문을 개별 질문으로 나눕니다."
    )

# Tool 2: 작업 유형 분류
def make_classify_task_tool(llm) -> BaseTool:
    def classify_task_tool(input: str) -> str:
        print(f"2: {input}")
        prompt = create_prompt(template_name="select_task")

        chain = LLMChain(llm=llm, prompt=prompt)
        return chain.invoke({"question": input})
    
    return Tool(
        name="ClassifyTaskTool",
        func=classify_task_tool,
        description="질문이 RDB 조회, VectorDB 조회, 의도 파악 불가 중 어떤 작업인지 분류합니다."
    )

# Tool 3: 테이블 및 컬럼 매핑
def make_sql_query_tool(llm) -> BaseTool:
    def sql_query_tool(question: str, table_columns: List[str]) -> str:
        print(f"3: {question}")
        prompt = create_prompt(template_name="keyword2column")
        chain = LLMChain(llm=llm, prompt=prompt)
        return chain.invoke({"question": question,
                             "table_columns": table_columns})
    
    return StructuredTool.from_function(
        name="SqlQueryTool",
        func=sql_query_tool,
        description="질문을 통해 사용가능한 데이터베이스 컬럼명을 선택합니다."
    )

# Tool 4: SQL 생성
def make_generate_sql_tool(llm) -> BaseTool:
    def generate_sql_tool(question: str, table_columns: List[str]) -> str:
        print(f"4: {table_columns}")
        prompt = create_prompt(template_name="query_generation")

        chain = LLMChain(llm=llm, prompt=prompt)
        return chain.invoke({"question": question,
                             "table_columns": table_columns,
                             "table_name": "BOOKS"})
        
    return StructuredTool.from_function(
        name="GenerateSqlTool",
        func=generate_sql_tool,
        description="질문과 컬럼을 받아 MySQL Query 를 생성합니다."
    )

# Tool 5: SQL 실행
def run_sql_tool(sql_query: str) -> str:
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


