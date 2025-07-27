from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain_core.tools import BaseTool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from typing import List, Dict, Any
from src.aladin.aladin_manager import AladinAPIManager
from src.tools.aladin_tools import AladinSearchTool
from src.prompt.prompt_template import BookSearchPrompts

class AladinAgent:
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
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
        
        return [
            AladinSearchTool(self.api_manager)
        ]
        
    def search(self, user_query: str) -> Dict[str, Any]:
        """검색 실행"""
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
        self.memory.clear()
    
    def get_chat_history(self) -> list:
        return self.memory.chat_memory.messages
            