from dotenv import load_dotenv
from pathlib import Path
import ray
from langchain_openai import ChatOpenAI
import traceback
from typing import Dict

from src.db.rdb.db_pool import DBPool
from src.graph.bookstore_graph import BookstoreGraph
from src.graph.state.graph_state import GraphState
from src.tools.tools import *
from src.db.vector_db.chroma_manager import ChromaDBManager
from src.util.custom_parser import CustomParser


GPT_VERSION = "gpt-4o-mini"

def init_worker() -> None:
    """
    워커 환경설정 함수
    """

    # 환경변수 로딩 (각 워커에서 독립적으로)
    dotenv_path = Path("src/config/.env")
    load_dotenv(dotenv_path=dotenv_path)
    # 데이터베이스 연결 초기화 (각 워커에서 독립적으로)
    DBPool()

@ray.remote
class BookstoreWorker:
    """
    Ray Actor를 사용한 Worker 클래스

    Attributes:
        llm(BaseLanguageModel): LLM 모델 객체
        chroma_manager: Chroma 연결 및 관리 객체
        tool_map: 사용할 Tool 정의 해놓은 Dictionary
        graph: LangGraph 객체
        app: LangGraph 실행 객체
    """

    def __init__(self):
        """
        Worker 초기화 함수
        """

        init_worker()
        # LLM 및 Chroma manager 초기화 (워커 내부에서)
        self.llm = ChatOpenAI(model=GPT_VERSION, temperature=0, verbose=True)
        self.chroma_manager = ChromaDBManager(ssl=False)
        # Tool 생성 (워커 내부에서)
        self.tool_map = self._create_tools()
        # Graph 생성 (워커 내부에서)
        self.graph = BookstoreGraph(
            tools=self.tool_map,
            llm=self.llm,
            chroma_manager=self.chroma_manager
        )
        self.app = self.graph.compile()

    def _create_tools(self) -> Dict:
        """
        Tool 생성 메서드

        Returns:
            dict: 사용할 Tool 정의 해놓은 Dictionary
        """

        keyword_mapping_tool = make_sql_query_tool(llm=self.llm)
        sql_generate_tool = make_generate_sql_tool(llm=self.llm)
        final_response_tool = make_final_response_tool(llm=self.llm)

        return {
            "KeywordMappingTool": keyword_mapping_tool,
            "SqlGenerateTool": sql_generate_tool,
            "RunSqlTool": run_sql_tool,
            "FinalResponseTool": final_response_tool
        }
    
    async def process_question(self, question: str) -> Dict:
        """
        질문 처리 메서드

        Args:
            question(str): 사용자 질문
        
        Returns:
            dict: LangGraph 실행 결과 Dictionary
                - success(bool): 성공 여부
                - question(str): 분리된 사용자 질문
                - result(str): 최종 실행 결과
                - error(str): 에러 발생한 경우 Stack Trace
        """

        try:
            # initial_state = create_initial_state(original_input=question)
            initial_state = GraphState(original_input=question, question_idx=0, results_log=[], has_books=False)
            final_state = await self.app.ainvoke(initial_state, debug=True)
            return {"success": True, "question": question, "result": final_state}
        except Exception:
            return {"success": False, "question": question, "error": str(traceback.format_exc())}
        
async def run_langgraph(user_input: str) -> str:
    """
    메인함수 - Ray Actor를 사용한 병렬처리

    Args:
        user_input(str): 사용자 질문

    Returns:
        str: 재질문 할 경우, 생성된 재질문 응답
    """

    flags = preprocess_user_input(user_input)
    if flags["is_abusive"]:
        return "부적절한 표현이 감지되었습니다. 도서 관련 질문으로 부탁드려요!"
    if flags["is_off_topic"]:
        return "저는 책과 관련된 주제에 대해서만 답변할 수 있어요.\n도서 추천이나 작가, 출판 관련 질문을 해주세요!"

    # Ray 초기화
    if not ray.is_initialized():
        ray.init()

    try:
        # 환경 설정 로딩 & 초기화
        dotenv_path = Path("src/config/.env")
        load_dotenv(dotenv_path=dotenv_path)
        DBPool()
        llm = ChatOpenAI(model=GPT_VERSION, temperature=0, verbose=True)

        # 재질문 여부 결정
        decide_requestion_tool = make_decide_requestion_tool(llm=llm)
        is_requestion = decide_requestion_tool.invoke(user_input)
        is_requestion_dict = CustomParser.parse_json_code_block(is_requestion.text())

        if is_requestion_dict["clarification_status"] == 'CLARIFICATION_NEEDED':
            return is_requestion_dict["response"]

        # 질문 분리
        split_question_tool = make_split_question_tool(llm=llm)
        split_questions = split_question_tool.invoke(user_input)
        
        split_questions_list = CustomParser.extract_split_question(text=split_questions.text())

        # 워커 Actor들 생성
        num_workers = min(len(split_questions_list), 4)  # 최대 4개 워커
        workers = [BookstoreWorker.remote() for _ in range(num_workers)]

        # 질문들을 워커들에 분배
        futures = []
        for i, question in enumerate(split_questions_list):
            worker = workers[i % num_workers]
            print(i, "============", question)
            future = worker.process_question.remote(question)
            futures.append(future)

        # 결과 수집
        results = ray.get(futures)

        # 성공한 결과만 출력
        successful_results = {r["question"]: r["result"] for r in results if r["success"]}
        failed_results = {r["question"]: r["error"] for r in results if not r["success"]}

        print("성공한 결과:")
        print(successful_results)

        if failed_results:
            print("\n실패한 결과:")
            print(failed_results)

        formatted_results_str = CustomParser.extract_and_join_all_content_fields("\n\n".join(
                str(r["result"].get("final_response", "")) 
                for r in results if r["success"]
            ))

        return formatted_results_str
    finally:
        ray.shutdown()


if __name__=="__main__":
    import asyncio
    # user_input = "셜록홈즈 시리즈 몇 권 있는지도 알려줘. 그리고 백엔드 관련 책도 알려줘. 그리고 우울할 때 보면 좋은 책 알려줘."
    user_input = "파이썬 입문자용 기초 프로그래밍 이해 책 검색하고 그 책 요약해줘"

    print("==================== START ====================")
    res = asyncio.run(run_langgraph(user_input))
    print(res)

# def run_langgraph(user_input: str) -> str:
#     """
#     LangGraph 기반 질문 응답 처리 함수

#     Args:
#         user_input (str): 사용자의 자연어 질문

#     Returns:
#         str: LangGraph 처리 결과 텍스트
#     """
#     # LangGraph 입력 상태 초기화
#     state = {"input": user_input}

#     # LangGraph 실행
#     response = langgraph_app.invoke(state)

#     # 응답에서 output 키 값을 추출
#     return response.get("output", "No response")

