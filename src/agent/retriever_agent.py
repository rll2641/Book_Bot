from langchain.memory import ConversationBufferMemory
from langchain.agents import AgentExecutor, create_tool_calling_agent
from typing import Dict, Any

from src.db.vector_db.chroma_manager import ChromaDBManager
from src.tools.retriever_tools import *
from src.retriever.chroma_retriever import MetadataRetriever, DescriptionRetriever, HybridRetriever
from src.util.prompt_template import BookSearchPrompts
from src.config.logger_config import Logger

class RetrieverAgent:
    """
    Vector DB 사용하여 검색하는 클래스

    Attributes:
        llm(BaseLanguageModel): LLM 모델 객체
        chroma_manager: Chroma DB 연결 객체
        memory: LLM 과의 대화 저장용 메모리 객체
        logger: 로깅 객체
        tools(list): 사용할 tool의 리스트
        prompt: 알라딘 API Tool 에서 사용할 프롬프트 템플릿
        agent: prompt, llm, tools 로 tool 선택하여 실행하는 agent (tool이 1개여서 불필요)
        agent_executor: agent 실행용 객체
    """
    
    def __init__(self, chroma_manager: ChromaDBManager, llm):
        """
        초기화 함수

        Args:
            chroma_manager: Chroma DB 연결 객체
            llm(BaseLanguageModel): LLM 모델 객체
        """

        self.logger = Logger.get()
        self.chroma_manager = chroma_manager
        self.llm = llm
        
        self.tools = self._initialize_tools()
        
        prompts = BookSearchPrompts()
        self.prompt = prompts.templates["select_tools"].template
        
        self.agent = create_tool_calling_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt
        )
        
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            max_iterations=3,
            handle_parsing_errors=True
        )
        
    def _initialize_tools(self) -> List[BaseTool]:
        """
        사용할 Tool 초기화 하는 함수

        Returns:
            List[BaseTool]: Tool 리스트
        """
    
        return [
            FilterMakerTool(),
            MetadataSearchTool(metadata_retriever=MetadataRetriever(self.chroma_manager)),
            DescriptionSearchTool(description_retriever=DescriptionRetriever(self.chroma_manager)),
            HybridSearchTool(hybrid_retriever=HybridRetriever(self.chroma_manager))
        ]
    
    def search(self, user_query: str) -> Dict[str, Any]:
        """
        검색 실행 함수

        Args:
            user_query(str): 사용자 질문

        Returns:
            Dict[str, Any]:
                - success(bool): 성공 여부
                - query(str): 분리된 사용자 질문
                - response: Agent 호출 결과값(AIMessage...)
                - chat_history(list(BaseMessage)): 메모리에 저장된 Agent 대화 기록
                - execution_time_ms: 실행 시간 (밀리초)
                - error: 에러 메세지
        """

        try:
            self.logger.info(f"사용자 질문: {user_query}")
            result = self.agent_executor.invoke({"input": user_query})
            return {
                "success": True,
                "query": user_query,
                "response": result["output"]
            }
        except Exception as e:
            self.logger.error(f"검색 중 오류 발생: {str(e)}")
            return {
                "success": False,
                "query": user_query,
                "error": str(e),
                "response": "죄송합니다. 검색 중 오류가 발생했습니다. 다시 시도해주세요."
            }
            
if __name__ == "__main__":
    print("=== Agent 디버깅 테스트 ===")
    import time
    from dotenv import load_dotenv
    from pathlib import Path
    dotenv_path = Path("../config/.env")
    load_dotenv(dotenv_path=dotenv_path)
    
    logger = Logger.get()
    
    # 기본 설정
    chroma_manager = ChromaDBManager(ssl=False, create_collections=False)
    
    query = "파이썬 입문자용 책"
    
    # 1단계: FilterMakerTool 테스트
    print(f"\n1. FilterMakerTool 테스트")
    filter_start = time.time()
    filter_tool = FilterMakerTool()
    try:
        filter_result = filter_tool._run(query)
        filter_time = time.time() - filter_start
        print(f"FilterMakerTool 완료: {filter_time:.3f}초")
        print(f"필터 결과: {filter_result}")
    except Exception as e:
        print(f"FilterMakerTool 실패: {e}")
        filter_result = None
    
    # 2단계: MetadataRetriever 직접 테스트
    print(f"\n2. MetadataRetriever 직접 테스트")
    retriever_start = time.time()
    metadata_retriever = MetadataRetriever(chroma_manager)
    try:
        # 필터 없이 테스트
        direct_results = metadata_retriever.search(query, n_results=5)
        retriever_time = time.time() - retriever_start
        print(f"MetadataRetriever 직접 호출: {retriever_time:.3f}초")
        print(f"결과 개수: {len(direct_results)}")
    except Exception as e:
        print(f"MetadataRetriever 직접 호출 실패: {e}")
    
    # 3단계: MetadataSearchTool 테스트 (올바른 파라미터로)
    print(f"\n3. MetadataSearchTool 테스트")
    tool_start = time.time()
    metadata_tool = MetadataSearchTool(metadata_retriever=metadata_retriever)
    try:
        # MetadataSearchTool은 JSON 문자열 하나만 받음
        search_result = metadata_tool._run(filter_result)
        tool_time = time.time() - tool_start
        print(f"MetadataSearchTool 완료: {tool_time:.3f}초")
        print(f"결과 길이: {len(str(search_result))}")
    except Exception as e:
        print(f"MetadataSearchTool 실패: {e}")
        search_result = None
    
    # 4단계: 실제 Agent 실행 시뮬레이션
    print(f"\n4. 실제 Agent 실행 시뮬레이션")
    
    # Agent의 실행 흐름을 수동으로 시뮬레이션
    total_start = time.time()
    
    print("  - LLM이 FilterMakerTool 선택...")
    step1_start = time.time()
    filter_result_sim = filter_tool._run(query)
    step1_time = time.time() - step1_start
    print(f"  - FilterMakerTool 실행: {step1_time:.3f}초")
    
    print("  - LLM이 MetadataSearchTool 선택...")  
    step2_start = time.time()
    if search_result:
        search_result_sim = search_result  # 이미 실행했으므로 재사용
        step2_time = 0.001
    else:
        try:
            search_result_sim = metadata_tool._run(filter_result_sim)
            step2_time = time.time() - step2_start
        except Exception as e:
            print(f"    MetadataSearchTool 시뮬레이션 실패: {e}")
            step2_time = 0.001
            search_result_sim = "실패"
    print(f"  - MetadataSearchTool 실행: {step2_time:.3f}초")
    
    print("  - LLM이 최종 응답 생성...")
    step3_start = time.time()
    # 실제로는 LLM 호출이 여기서 발생
    time.sleep(0.5)  # LLM 응답 시간 시뮬레이션
    step3_time = time.time() - step3_start
    print(f"  - 최종 응답 생성: {step3_time:.3f}초")
    
    total_time = time.time() - total_start
    print(f"\n전체 Agent 시뮬레이션 시간: {total_time:.3f}초")
    
    # 5단계: 실제 문제 확인을 위한 상세 로깅
    print(f"\n5. 상세 성능 분석")
    print("MetadataRetriever.search 메서드 내부 로직 테스트...")
    
    # 실제 MetadataRetriever의 search 메서드 로직을 단계별로 실행
    import requests
    
    # 임베딩 생성
    embed_start = time.time()
    response = requests.post("http://localhost:8000/embed-question", json={"question": query})
    query_embeddings = response.json()["embedding"]
    embed_time = time.time() - embed_start
    print(f"  - 임베딩 생성: {embed_time:.3f}초")
    
    # ChromaDB 쿼리 (n_results * 3)
    collection = chroma_manager._get_collection('book_metadata')
    chroma_start = time.time()
    search_results = collection.query(
        query_embeddings=[query_embeddings],
        n_results=5 * 3,  # 원본 코드처럼
        include=['documents', 'metadatas', 'distances']
    )
    chroma_time = time.time() - chroma_start
    print(f"  - ChromaDB 쿼리 (n_results*3): {chroma_time:.3f}초")
    
    # 후처리 루프 시뮬레이션
    post_start = time.time()
    results = []
    if search_results['ids'] and len(search_results['ids'][0]) > 0:
        for i, doc_id in enumerate(search_results['ids'][0]):
            distance = search_results['distances'][0][i]
            similarity = 1 / (1 + distance)
            metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
            
            # 실제 후처리 로직 시뮬레이션 (필터 조건들)
            should_include = True
            # 여기서 복잡한 날짜 정규화나 문자열 검색이 발생할 수 있음
            
            if should_include:
                results.append({
                    'document_id': doc_id,
                    'content': search_results['documents'][0][i] if search_results['documents'] else "",
                    'metadata': metadata,
                    'score': similarity
                })
            
            if len(results) >= 5:
                break
    
    post_time = time.time() - post_start
    print(f"  - 후처리 루프: {post_time:.3f}초")
    print(f"  - 최종 결과 개수: {len(results)}")
    
    print(f"\n총 분석 완료!")