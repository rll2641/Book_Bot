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
        
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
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
            memory=self.memory,
            verbose=True,
            max_iterations=5,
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
                "response": result["output"],
                "chat_history": self.memory.chat_memory.messages
            }
        except Exception as e:
            self.logger.error(f"검색 중 오류 발생: {str(e)}")
            return {
                "success": False,
                "query": user_query,
                "error": str(e),
                "response": "죄송합니다. 검색 중 오류가 발생했습니다. 다시 시도해주세요."
            }
    
    def clear_memory(self):
        """
        메모리 초기화 함수
        """

        self.memory.clear()
        self.logger.info("대화 기록이 초기화되었습니다.")
    
    def get_chat_history(self) -> list:
        """
        LLM 과 채팅 기록 조회하는 함수

        Returns:
            list: 채팅 기록
        """

        return self.memory.chat_memory.messages