from dotenv import load_dotenv
from pathlib import Path
import ray
from langchain_openai import ChatOpenAI

from db.db_pool import DBPool
from src.agent.bookstore_graph import BookstoreGraph
from src.schema.graph_state import create_initial_state
from src.tools.tools import make_split_question_tool, make_classify_task_tool, make_sql_query_tool, make_generate_sql_tool, run_sql_tool
from src.db.chroma_manager import ChromaDBManager

DBPool()

"""1. 환경변수 로딩"""
dotenv_path = Path("src/config/.env")
load_dotenv(dotenv_path=dotenv_path)

user_input = "셜록홈즈 시리즈 몇 권 있는지도 알려줘. 그리고 백엔드 관련 책도 알려줘. 그리고 우울할 때 보면 좋은 책 알려줘."

@ray.remote
def run_graph_for_question(question: str, tool_map: dict, llm, chroma_manager):
    graph = BookstoreGraph(tools=tool_map, llm=llm, chroma_manager=chroma_manager)
    app = graph.compile()
    initial_state = create_initial_state(original_input=question)
    final_state = app.invoke(initial_state)

    return question, final_state["results"]

def main(user_input: str):
    """2. LLM 설정, Chroma manager 초기화"""
    llm = ChatOpenAI(model="gpt-4o", temperature=0, verbose=True)
    chroma = ChromaDBManager(ssl=False)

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

    """4. 초기 상태 설정(질문 분리 및 의도 파악)"""
    res = tool_map["SplitQuestionTool"].invoke(user_input)
    split_questions = [q.split(". ", 1)[1] for q in res["text"].split("\n")]

    """5. Graph 생성 및 병렬 실행"""
    futures = [run_graph_for_question.remote(q, tool_map, llm, chroma) for q in split_questions]
    results = ray.get(futures)

    print({q: a for q, a in results})


main(user_input=user_input)

