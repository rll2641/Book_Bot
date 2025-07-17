'''
    청킹 전략 
        수정 : 데이터베이스 컬럼 및 사용자 질문 
'''
from typing import List, Dict, Any, Union
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

'''
    클래스 정의 : 텍스트를 분할하지 않는 전략 클래스
'''

class NoopTextSplitter:
    def split_text(self, text: str) -> List[str]:
        return [text]

    def create_documents(self, texts: List[str]) -> List[Any]:
        return [Document(page_content=text) for text in texts]
    
'''
    클래스 정의 : 도서 데이터 청킹 전략 
        1. RecursiveCharacterTextSplitter
        2. Semantic Chunking
        3. NoopTextSplitter
        
    메서드 정의 : 
    
        get_splitter :
            정의 : 콘텐츠 타입에 따른 적절한 분할기 반환 ("어떤 청킹 전략을 사용해야 하는지 선택")
            content_type에 맞는 분할기(splitter) 객체를 반환
            만약 없는 타입이면 기본 content 분할기 반환
            
        _create_description_splitter : 
            정의 : 도서 요약용 재귀 청킹 전략
            chunk_size에 description 컬럼의 Mean 값 삽입 (Mean은 애매함 -> Mean 값 아래는 청킹X)
            chunk_overlap : chunk_size에 30%값 삽입
            
        _create_description_semantic_splitter :
            정의 : 도서 요약용 semantic 청킹 전략
            OpenAIEmbeddings 사용하여 각 문장을 벡터로 변환
            OpenAIEmbeddings 외에 다른 전략 사용 (파라미터 확인)
        
        chnks_book_data :
            정의 : 도서 데이터를 입력받아, 타입별로 청킹하여 조각 리스트로 반환
            base_metadata : 해당 데이터는 청킹 전략을 사용하지 않음
        
'''

class BookChunkingStrategy:
    
    def __init__(self):
        self.strategies = {
            'description' : self._create_description_splitter(),
            'description_semantic' : self._create_description_semantic_splitter(),
            'no_split' : NoopTextSplitter()
        }
        
    def get_splitter(self, content_type: str) -> Union[RecursiveCharacterTextSplitter,
                                                       SemanticChunker, NoopTextSplitter]:
        return self.strategies.get(content_type, self.strategies['no_split'])
        
    def _create_description_splitter(self) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=110,
            chunk_overlap=25,
            length_function=len,
            separators=[". ", "다. ", "다.", "고, ", "며, ", "\n", " "]
        )
        
    def _create_description_semantic_splitter(self) -> SemanticChunker:
        return SemanticChunker(OpenAIEmbeddings(),
                               breakpoint_threshold_type="percentile",
                                breakpoint_threshold_amount=70,)
    
    def chunks_book_data(self, book_data: Dict[str, Any], 
                         use_semantic: bool = False, no_split: bool = False) -> List[Dict[str, Any]] :
        
        chunks = []
        
        # 실제 컬럼으로 고치기
        base_metadata = {
            'isbn': book_data.get('id'),
            'title': book_data.get('title'),
            'author': book_data.get('author'),
            'genre': book_data.get('genre'),
            'publication_year': book_data.get('publication_year')
        }
        
        if book_data.get('description'):
            
            if no_split:
                splitter = self.strategies['no_split']
            else:
                strategy_key = 'description_semantic' if use_semantic else 'description'
                splitter = self.strategies[strategy_key]
            
            if isinstance(splitter, SemanticChunker):
                documents = splitter.create_documents([book_data['description']])
                desc_chunks = [doc.page_content for doc in documents]
            elif isinstance(splitter, RecursiveCharacterTextSplitter) or isinstance(splitter, NoopTextSplitter):
                desc_chunks = splitter.split_text(book_data['description'])
            else:
                desc_chunks = [book_data['description']]
            
            for i, chunk in enumerate(desc_chunks):
                chunks.append({
                    'text': chunk,
                    'content_type': 'description',
                    'chunking_strategy': 'no_split' if no_split else ('semantic' if use_semantic else 'recursive'),
                    'chunk_index': i,
                    **base_metadata
                })
                
        return chunks
    
# 실행되는 예제
if __name__ == "__main__":
     # 도서 데이터 예시
    book_data = {
        'id': '9788956746425',
        'title': '혼자 공부하는 파이썬',
        'author': '윤인성',
        'genre': '컴퓨터/IT',
        'publication_year': 2024,
        'description': '챗GPT를 시작으로 펼쳐진 생성 AI 시대에 맞춰 설명과 예제를 다듬고, 최신 경향과 심화 내용을 보충했다. 또한 이번 개정 2판도 50만 코딩 유튜버인 조코딩과 협업을 통해 유튜브 동영상을 제공해 파이썬을 더 쉽게 공부할 수 있다.'
    }
    
    # 청킹 전략 인스턴스 생성
    chunking_strategy = BookChunkingStrategy()
    
    # RecursiveCharacterTextSplitter 사용
    recursive_chunks = chunking_strategy.chunks_book_data(book_data, use_semantic=False)
    print("=== Recursive Chunking ===")
    for chunk in recursive_chunks:
        print(f"청크 {chunk['chunk_index']}: {chunk['text']}")
        print(f"청크 길이 {len(chunk['text'])}")
        print(f"전략: {chunk['chunking_strategy']}")
        print("-" * 50)
    
    # Semantic Chunking 사용
    semantic_chunks = chunking_strategy.chunks_book_data(book_data, use_semantic=True)
    print("\n=== Semantic Chunking ===")
    for chunk in semantic_chunks:
        print(f"청크 {chunk['chunk_index']}: {chunk['text']}")
        print(f"전략: {chunk['chunking_strategy']}")
        print("-" * 50)

    # No Split 사용
    no_split_chunks = chunking_strategy.chunks_book_data(book_data, no_split=True)
    print("\n=== No Split Chunking ===")
    for chunk in no_split_chunks:
        print(f"청크 {chunk['chunk_index']}: {chunk['text']}")
        print(f"전략: {chunk['chunking_strategy']}")
        print("-" * 50)