from langchain.memory import ConversationBufferMemory
from langchain_core.tools import BaseTool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from typing import List, Dict, Any

from src.tools.aladin_manager import AladinAPIManager
from src.tools.aladin_tools import AladinSearchTool
from src.util.prompt_template import BookSearchPrompts

class AladinAgent:
    """
    알라딘 API 사용하여 검색하는 클래스

    Attributes:
        llm(BaseLanguageModel): LLM 모델 객체
        memory: LLM 과의 대화 저장용 메모리 객체
        api_manager: 알라딘 API 와 통신하는 객체
        tools(list): 사용할 tool의 리스트
        prompt: 알라딘 API Tool 에서 사용할 프롬프트 템플릿
        agent: prompt, llm, tools 로 tool 선택하여 실행하는 agent (tool이 1개여서 불필요)
        agent_executor: agent 실행용 객체
    """
    
    def __init__(self, llm):
        """
        초기화 함수

        Args:
            llm(BaseLanguageModel): LLM 모델 객체
        """

        self.llm = llm
        
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        self.api_manager = AladinAPIManager()
        
        self.tools = self._initial_tools()
        
        prompts = BookSearchPrompts()
        self.prompt = prompts.templates["aladin_tools"].template
        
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
            max_iterations=3
        )
    
    def _initial_tools(self) -> List[BaseTool]:
        """
        사용할 Tool 초기화 하는 함수

        Returns:
            List[BaseTool]: Tool 리스트
        """
        
        return [
            AladinSearchTool(self.api_manager)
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
                - source: "aladin_api" 로 고정값
        """

        try:
            
            result = self.agent_executor.invoke({"input": user_query})
            
            return {
                "success": True,
                "query": user_query,
                "response": result["output"],
                "source": "aladin_api",
                "chat_history": self.memory.chat_memory.messages
            }
            
        except Exception as e:
            return {
                "success": False,
                "query": user_query,
                "error": str(e),
                "response": "죄송합니다. 알라딘 API 검색 중 오류가 발생했습니다. 다시 시도해주세요.",
                "source": "aladin_api"
            }
    
    def clear_memory(self):
        """
        메모리 초기화 함수
        """

        self.memory.clear()
    
    def get_chat_history(self) -> list:
        """
        LLM 과 채팅 기록 조회하는 함수

        Returns:
            list: 채팅 기록
        """

        return self.memory.chat_memory.messages
            