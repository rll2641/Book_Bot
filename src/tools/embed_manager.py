from typing import List, Dict, Any
from src.tools.embedding_strategy import *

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