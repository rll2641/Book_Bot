from dotenv import load_dotenv
from pathlib import Path

from langchain_openai import ChatOpenAI

import logging

from db.db_pool import DBPool
from src.agent.bookstore_graph import BookstoreGraph
from src.schema.graph_state import create_initial_state
from src.tools.tools import make_split_question_tool, make_classify_task_tool, make_sql_query_tool, make_generate_sql_tool, run_sql_tool


DBPool()

logging.basicConfig(level=logging.ERROR)

"""1. 환경변수 로딩"""
dotenv_path = Path("src/config/.env")
load_dotenv(dotenv_path=dotenv_path)

user_input = "셜록홈즈 시리즈 몇 권 있는지도 알려줘. 그리고 백엔드 관련 책도 알려줘. 그리고 우울할 때 보면 좋은 책 알려줘."

"""2. LLM 설정"""
llm = ChatOpenAI(model="gpt-4o", temperature=0, verbose=True)

"""3. Tool 생성"""
split_question_tool = make_split_question_tool(llm=llm)
classify_task_tool = make_classify_task_tool(llm=llm)
keyword_mapping_tool = make_sql_query_tool(llm=llm)
sql_generate_tool = make_generate_sql_tool(llm=llm)

tool_map = {
    "SplitQuestionTool": split_question_tool,
    "ClassifyTaskTool": classify_task_tool,
    "KeywordMappingTool": keyword_mapping_tool,
    "SqlGenerateTool": sql_generate_tool,
    "RunSqlTool": run_sql_tool
}

"""4. Graph 생성 및 실행"""
graph = BookstoreGraph(tools=tool_map)

app = graph.compile()

initial_state = create_initial_state(original_input=user_input)

final_state = app.invoke(initial_state)

print(final_state["query_results"])  # RDB에서 조회된 최종 답변
print(final_state["results"]) 
