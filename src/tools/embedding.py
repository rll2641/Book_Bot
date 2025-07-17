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
    
class QuestionEmbeddingStrategy(BaseEmbeddingStrategy):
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
            'description': DescriptionEmbeddingStrategy(),
            'user_question': QuestionEmbeddingStrategy()
        }
        
    def get_strategy(self, content_type: str) -> EmbeddingStrategy:
        if content_type == 'description':
            return self.strategies['description']
        elif content_type == 'metadata':
            return self.strategies['metadata']
        else:
            return self.strategies['user_question']
    
    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # 전략별로 청크 그룹화
        single_embed_groups = {
            'description': [],
            'user_question': []
        }
        batch_embed_groups = {
            'metadata': []
        }
        
        # 청크를 content_type에 따라 분류
        for i, chunk in enumerate(chunks):
            content_type = chunk.get('content_type', 'metadata')
            
            if content_type in ['description', 'user_question']:
                single_embed_groups[content_type].append((i, chunk))
            else:
                batch_embed_groups['metadata'].append((i, chunk))
        
        # 단일 임베딩 처리
        for strategy_key, group in single_embed_groups.items():
            if not group:
                continue
                
            strategy = self.strategies[strategy_key]
            
            for original_idx, chunk in group:
                # 단일 텍스트 임베딩
                embedding = strategy.embed_text(chunk['text'])
                chunks[original_idx]['embedding'] = embedding
                chunks[original_idx]['embedding_model'] = strategy.get_model_name()
                chunks[original_idx]['embedding_dimension'] = strategy.get_dimension()
                chunks[original_idx]['embedding_type'] = 'single'
        
        # 배치 임베딩 처리
        for strategy_key, group in batch_embed_groups.items():
            if not group:
                continue
                
            strategy = self.strategies[strategy_key]
            texts = [chunk['text'] for _, chunk in group]
            
            # 배치 텍스트 임베딩
            embeddings = strategy.embed_batch(texts)
            
            for (original_idx, chunk), embedding in zip(group, embeddings):
                chunks[original_idx]['embedding'] = embedding
                chunks[original_idx]['embedding_model'] = strategy.get_model_name()
                chunks[original_idx]['embedding_dimension'] = strategy.get_dimension()
                chunks[original_idx]['embedding_type'] = 'batch'
        
        return chunks
    
    # 개별 필드 임베딩 (title, author, category 따로 임베딩 현재 사용하지 않음, 추후 사용할 수 있으니 보류)
    def embed_metadata_separated(self, metadata: Dict[str, Any]) -> Dict[str, List[float]]:
        metadata_embeddings = {}
        strategy = self.strategies['metadata']
        
        # 개별 필드 임베딩
        fields_to_embed = ['title', 'author', 'category']
        for field in fields_to_embed:
            if metadata.get(field):
                metadata_embeddings[field] = strategy.embed_text(metadata[field])
        
        # 추가 정보 저장
        if metadata_embeddings:
            metadata_embeddings['embedding_model'] = strategy.get_model_name()
            metadata_embeddings['embedding_dimension'] = strategy.get_dimension()
        
        return metadata_embeddings