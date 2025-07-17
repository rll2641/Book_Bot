'''
    임베딩 전략
'''

from typing import List, Dict, Any, Tuple
from abc import ABC, abstractmethod
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# 임베딩 전략, 모델 2개 사용

'''
    추상 클래스 정의 : 임베딩 전략
    메서드 정의 : 
        embed_text : 단일 텍스트를 임베딩
        embed_batch : 배치 텍스트를 임베딩
        get_dimension : 임베딩 차원 반환
        get_model_name : 모델명 반환
'''
class EmbeddingStrategy(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        pass
    
'''
    구체적 임베딩 전략 구현
    
    클래스 정의 : 
        메타데이터 임베딩 전략
    메서드 정의 : 
        embed_text : 단일 텍스트 문자를 임베딩 -> 단일 임베딩 벡터
        embed_batch : 문자열 리스트를 임베딩 -> 임베딩 벡터들의 리스트
'''
class BaseEmbeddingStrategy(EmbeddingStrategy):

    def __init__(self, model_name: str):
        token = os.environ["HUGGINGFACEHUB_API_TOKEN"]
        if not token:
            raise RuntimeError("환경변수 HUGGINGFACEHUB_API_TOKEN 이 설정되어 있지 않습니다.")
        self.model_name: str = model_name
        self.embeddings = HuggingFaceEndpointEmbeddings(
            model=self.model_name,
            huggingfacehub_api_token=token
        )

    def embed_text(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def get_model_name(self) -> str:
        return self.model_name

'''
    클래스 정의 :
        각 모델에 맞는 차원 삽입
'''
class MetaDataEmbeddingStrategy(BaseEmbeddingStrategy):
    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large-instruct")

    def get_dimension(self) -> int:
        return 1024


class DescriptionEmbeddingStrategy(BaseEmbeddingStrategy):
    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large-instruct")

    def get_dimension(self) -> int:
        return 1024
    
'''
    임베딩 전략 매니저 클래스
    
    클래스 정의 : 
        도서 데이터 임베딩 관리자
    메서드 정의 : 
        get_strategy : 콘텐츠 타입에 따른 최적 전략 반환
        embed_chunks : 청킹된 데이터를 전략별로 임베딩
        embed_metadata_separated : 메타데이터를 필드별로 분리 임베딩
'''
class BookEmbeddingManager:
    def __init__(self):
        self.strategies = {
            'metadata': MetaDataEmbeddingStrategy(),      
            'description': DescriptionEmbeddingStrategy() 
        }
        
    def get_strategy(self, content_type: str) -> EmbeddingStrategy:
        if content_type == 'description':
            return self.strategies['description']
        else:
            return self.strategies['metadata']
    
    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        strategy_groups = {
            'metadata': [],
            'description': []
        }
        
        for i, chunk in enumerate(chunks):
            content_type = chunk.get('content_type', 'metadata')
            strategy_key = 'description' if content_type == 'description' else 'metadata'
            strategy_groups[strategy_key].append((i, chunk))
        
        for strategy_key, group in strategy_groups.items():
            if not group:
                continue
                
            strategy = self.strategies[strategy_key]
            texts = [chunk['text'] for _, chunk in group]
            
            embeddings = strategy.embed_batch(texts)
            
            for (original_idx, chunk), embedding in zip(group, embeddings):
                chunks[original_idx]['embedding'] = embedding
                chunks[original_idx]['embedding_model'] = strategy.get_model_name()
                chunks[original_idx]['embedding_dimension'] = strategy.get_dimension()
        
        return chunks
    
    def embed_metadata_separated(self, metadata: Dict[str, Any]) -> Dict[str, List[float]]:
        metadata_embeddings = {}
        strategy = self.strategies['metadata']
        
        # 개별 필드 임베딩
        fields_to_embed = ['title', 'author', 'genre']
        for field in fields_to_embed:
            if metadata.get(field):
                metadata_embeddings[field] = strategy.embed_text(metadata[field])
        
        # 추가 정보 저장
        if metadata_embeddings:
            metadata_embeddings['embedding_model'] = strategy.get_model_name()
            metadata_embeddings['embedding_dimension'] = strategy.get_dimension()
        
        return metadata_embeddings
    
    def embed_book_complete(self, chunks: List[Dict[str, Any]], 
                           metadata: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

        embedded_chunks = self.embed_chunks(chunks)
        
        embedded_metadata = self.embed_metadata_separated(metadata)
        
        return embedded_chunks, embedded_metadata
    
# 실행 예제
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
    
    # 예시 청크 데이터
    chunks = [
        {
            'text': '챗GPT를 시작으로 펼쳐진 생성 AI 시대에 맞춰 설명과 예제를 다듬고, 최신 경향과 심화 내용을 보충했다.',
            'content_type': 'description',
            'chunk_index': 0,
            'book_id': '9788956746425',
            'title': '혼자 공부하는 파이썬',
            'author': '윤인성'
        },
        {
            'text': '또한 이번 개정 2판도 50만 코딩 유튜버인 조코딩과 협업을 통해 유튜브 동영상을 제공해 파이썬을 더 쉽게 공부할 수 있다.',
            'content_type': 'description',
            'chunk_index': 1,
            'book_id': '9788956746425',
            'title': '혼자 공부하는 파이썬',
            'author': '윤인성'
        }
    ]
    
    metadata = {
        'book_id': '9788956746425',
        'title': '혼자 공부하는 파이썬',
        'author': '윤인성',
        'genre': '컴퓨터/IT',
        'publication_year': 2024
    }
    
    # 임베딩 매니저 생성
    embedding_manager = BookEmbeddingManager()
    
    # 전체 임베딩 처리
    embedded_chunks, embedded_metadata = embedding_manager.embed_book_complete(chunks, metadata)
    
    print("=== 청크 임베딩 결과 ===")
    for chunk in embedded_chunks:
        print(f"청크 {chunk['chunk_index']}: {chunk['text'][:50]}...")
        print(f"임베딩 모델: {chunk['embedding_model']}")
        print(f"임베딩 차원: {chunk['embedding_dimension']}")
        print(f"임베딩 벡터 (처음 5개): {chunk['embedding'][:5]}")
        print("-" * 50)
    
    print("\n=== 메타데이터 임베딩 결과 ===")
    for field, value in embedded_metadata.items():
        if field not in ['embedding_model', 'embedding_dimension']:
            print(f"{field}: {value[:5]}... (차원: {len(value)})")
    
    print(f"\n메타데이터 임베딩 모델: {embedded_metadata.get('embedding_model')}")
    print(f"메타데이터 임베딩 차원: {embedded_metadata.get('embedding_dimension')}")