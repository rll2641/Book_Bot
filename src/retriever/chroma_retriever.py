from src.tools.chroma_manager import ChromaDBManager
from src.config.logger_config import Logger
from typing import Any, List, Dict
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections import Counter
import re
import math
import requests

@dataclass
class SearchResult:
    document_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    search_type: str

class RetrieverStrategy(ABC):
    
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.logger = Logger.get()
        
    @abstractmethod
    def search(self, query: str, n_results: int = 5, **kwargs) -> List[SearchResult]:
        pass

class MetadataRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('book_metadata')
        self.chroma_manager = chroma_manager
        self.metadata_collection = self.chroma_manager._get_collection(self.collection_name)
        
        self.k1 = 1.5  # 용어 빈도 포화 파라미터
        self.b = 0.75  # 문서 길이 정규화 파라미터
        
        self.logger.info("데이터 로딩 및 인덱스 구축 시작...")
        self._initialize_cache()
        self.logger.info("데이터 로딩 및 인덱스 구축 완료!")
        
    def _initialize_cache(self):
        """
        초기화 시 모든 데이터를 로드하고 필요한 값들을 사전 계산
        """
        # 1. 모든 문서 데이터를 한 번만 로드
        self.all_docs = self.metadata_collection.get()
        self.total_docs = len(self.all_docs['ids'])
        
        # 2. 각 문서의 토큰화된 텍스트와 길이 사전 계산
        self.doc_tokens_cache = {}
        self.doc_lengths = {}
        total_length = 0
        
        for i, doc_id in enumerate(self.all_docs['ids']):
            metadata = self.all_docs['metadatas'][i] if self.all_docs['metadatas'] else {}
            document_text = self.all_docs['documents'][i] if self.all_docs['documents'] else ""
            
            # 문서 텍스트와 메타데이터 결합
            combined_text = self._combine_document_fields(document_text, metadata)
            doc_tokens = self._tokenize(combined_text)
            
            # 캐시에 저장
            self.doc_tokens_cache[doc_id] = doc_tokens
            self.doc_lengths[doc_id] = len(doc_tokens)
            total_length += len(doc_tokens)
        
        self.avg_doc_length = total_length / self.total_docs if self.total_docs > 0 else 1.0
        
        self.vocabulary = set()
        self.term_doc_freq = {} 
        
        for doc_id, tokens in self.doc_tokens_cache.items():
            unique_tokens = set(tokens)
            self.vocabulary.update(unique_tokens)
            
            for token in unique_tokens:
                self.term_doc_freq[token] = self.term_doc_freq.get(token, 0) + 1
        
        # 5. IDF 값 사전 계산
        self.idf_cache = {}
        for term in self.vocabulary:
            docs_with_term = self.term_doc_freq.get(term, 0)
            if docs_with_term > 0:
                idf = math.log((self.total_docs - docs_with_term + 0.5) / (docs_with_term + 0.5))
                self.idf_cache[term] = max(0.0, idf)
            else:
                self.idf_cache[term] = 0.0
        
        self.logger.info(f"인덱스 구축 완료: {self.total_docs}개 문서, {len(self.vocabulary)}개 고유 용어")
        
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
        
        search_terms = self._extract_search_terms(query)
        
        if not search_terms:
            return []
        
        results = []
        
        for i, doc_id in enumerate(self.all_docs['ids']):
            metadata = self.all_docs['metadatas'][i] if self.all_docs['metadatas'] else {}
            document_text = self.all_docs['documents'][i] if self.all_docs['documents'] else ""
            
            doc_tokens = self.doc_tokens_cache[doc_id]
            doc_length = self.doc_lengths[doc_id]
            
            score = self._calculate_bm25_score_optimized(search_terms, doc_tokens, doc_length)
            
            if score > 0:
                result = SearchResult(
                    document_id=doc_id,
                    content=document_text,
                    metadata=metadata,
                    score=score,
                    search_type="sparse_optimized"
                )
                results.append(result)
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:n_results]

    def _extract_search_terms(self, query: str) -> List[str]:
        
        terms = self._tokenize(query)
        return list(set(terms))   
        
    def _tokenize(self, text: str) -> List[str]:

        text = re.sub(r'[^\w\s]', ' ', text.lower())
        tokens = [token for token in text.split() if token.strip()]
        return tokens
    
    def _combine_document_fields(self, document_text: str, metadata: Dict) -> str:

        fields = [
            document_text,
            metadata.get('title', ''),
            metadata.get('author', ''),
            metadata.get('category', ''),
            str(metadata.get('pubDate', '')),
            str(metadata.get('priceSales', '')),
            str(metadata.get('bestRank', '')),
            str(metadata.get('stock', ''))
        ]
        return ' '.join(str(field) for field in fields if field)
    
    def _calculate_bm25_score_optimized(self, query_terms: List[str], doc_tokens: List[str], doc_length: int) -> float:
        
        if doc_length == 0:
            return 0.0
        
        doc_term_freq = Counter(doc_tokens)
        
        score = 0.0
        for term in query_terms:
            tf = doc_term_freq.get(term, 0)
            if tf == 0:
                continue
            
            idf = self.idf_cache.get(term, 0.0)
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
            
            score += idf * (numerator / denominator)
        
        return score

class DescriptionRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('book_description')
        self.chroma_manager = chroma_manager
        self.description_collection = self.chroma_manager._get_collection(self.collection_name)
        
        try:
            from src.tools.embed_manager import BookEmbeddingManager
            from src.tools.embedding_strategy import DescriptionEmbeddingStrategy
            self.embedding_manager = BookEmbeddingManager()
            self.embedding_strategy = DescriptionEmbeddingStrategy()
        except ImportError:
            self.logger.warning("임베딩 모듈을 찾을 수 없습니다. DescriptionRetriever를 사용할 수 없습니다.")
            self.embedding_strategy = None
    
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
        if not self.embedding_strategy:
            return []
            
        response = requests.post("http://localhost:8000/embed-question", 
                               json={"question": query})
        query_embeddings = response.json()["embedding"]
        
        search_results = self.description_collection.query(
            query_embeddings=[query_embeddings],
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )
        
        results = []
        
        if search_results['ids'] and len(search_results['ids'][0]) > 0:
            for i, doc_id in enumerate(search_results['ids'][0]):
                distance = search_results['distances'][0][i]
                similarity = 1 / (1 + distance)
                
                document_text = search_results['documents'][0][i] if search_results['documents'] else ""
                metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
                
                result = SearchResult(
                    document_id=doc_id,
                    content=document_text,
                    metadata=metadata,
                    score=similarity,
                    search_type="dense"
                )
                
                results.append(result)
                
        return results

class BookRetriever(BaseRetriever):

    strategy: str = "metadata"
    chroma_manager: Any = None
    strategies: Dict[str, Any] = {}
    
    def __init__(self, strategy: str = "metadata", ssl: bool = False, **kwargs):
        super().__init__(**kwargs)
        
        object.__setattr__(self, 'strategy', strategy)
        object.__setattr__(self, 'chroma_manager', ChromaDBManager(ssl=ssl, create_collections=False))
        object.__setattr__(self, 'strategies', {
            "metadata": MetadataRetriever(self.chroma_manager),
            "description": DescriptionRetriever(self.chroma_manager)
        })
        
    def _get_relevant_documents(
        self, 
        query: str, 
        *, 
        run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        
        strategy = self.strategies[self.strategy]
        results = strategy.search(query)
        
        documents = []
        
        for result in results:
            doc = Document(
                page_content=result.content,
                metadata={
                    **result.metadata,
                    "search_score": result.score,
                    "search_strategy": self.strategy,
                    "document_id": result.document_id
                }
            )
            documents.append(doc)
        
        return documents