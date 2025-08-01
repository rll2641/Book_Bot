from dotenv import load_dotenv
from pathlib import Path
from src.agent.retriever_agent import RetrieverAgent
from src.db.vector_db.chroma_manager import ChromaDBManager
from src.util.prompt_template import *
from langchain_openai import ChatOpenAI

dotenv_path = Path("../config/.env")
load_dotenv(dotenv_path=dotenv_path)

class BookSearchAgentManager:
    def __init__(self, model_name: str = "gpt-4o"):
        self.chroma_manager = ChromaDBManager(ssl=False)
        self.agent = RetrieverAgent(self.chroma_manager, ChatOpenAI(model="gpt-4o", temperature=0))
        print("✅ BookSearchAgent 초기화 완료!")
    
    def interactive_search(self):
        """대화형으로 도서 검색을 수행합니다."""
        print("\n🔍 도서 검색 에이전트에 오신 것을 환영합니다!")
        print("찾고 싶은 책에 대해 자유롭게 질문해보세요.")
        print("종료하려면 'quit', 'exit', '종료'를 입력하세요.\n")
        
        while True:
            user_input = input("\n❓ 질문: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '종료', 'q']:
                print("👋 검색을 종료합니다. 감사합니다!")
                break
            
            if not user_input:
                print("질문을 입력해주세요.")
                continue
            
            print("\n🔍 검색 중입니다...")
            # 수정된 search 메서드 호출 (불필요한 두 번째 인자 제거)
            result = self.agent.search(user_input)
            
            if result["success"]:
                print(f"\n✅ 검색 완료!\n{result['response']}")
            else:
                print(f"\n❌ 검색 실패: {result['error']}")

if __name__ == "__main__":
    manager = BookSearchAgentManager()

    print("\n=== 대화형 모드 ===")
    manager.interactive_search()
