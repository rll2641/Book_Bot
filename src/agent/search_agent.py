from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.agents import AgentExecutor, create_tool_calling_agent
from typing import Dict, Any
from src.tools.chroma_manager import ChromaDBManager
from src.tools.retriever_tools import *
from src.retriever.chroma_retriever import MetadataRetriever, DescriptionRetriever, HybridRetriever
from src.prompt.prompt_template import BookSearchPrompts
from src.config.logger_config import Logger

class BookSearchAgent:
    
    def __init__(self, chroma_manager: ChromaDBManager, model_name: str = "gpt-4o-mini"):
        self.logger = Logger.get()
        self.chroma_manager = chroma_manager
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        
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
        
    def _initialize_tools(self) -> list:
    
        return [
            FilterMakerTool(),
            MetadataSearchTool(metadata_retriever=MetadataRetriever(self.chroma_manager)),
            DescriptionSearchTool(description_retriever=DescriptionRetriever(self.chroma_manager)),
            HybridSearchTool(hybrid_retriever=HybridRetriever(self.chroma_manager))
        ]
    
    def search(self, user_query: str) -> Dict[str, Any]:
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
        self.memory.clear()
        self.logger.info("대화 기록이 초기화되었습니다.")
    
    def get_chat_history(self) -> list:
        return self.memory.chat_memory.messages