from src.tools.chroma_manager import ChromaDBManager
from src.config.logger_config import Logger
from src.tools.embed_manager import BookEmbeddingManager
from src.llm.query_processor import LLMQueryProcessor
from src.tools.embedding_strategy import DescriptionEmbeddingStrategy
from typing import Any, List, Dict
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections import Counter
import re
import math

"""
    클래스 정의 : 검색 결과를 표준화하기 위한 데이터 클래스
    
    클래스 변수 정의 :
        document_id : 문서의 고유 식별자
        content : 문서의 텍스트 내용
        metadata : 문서의 메타데이터
        score : 검색 관련성 점수 (높을수록 관련성 높음)
        search_type : 검색에 사용된 전략 타입 ("sparse" 또는 "dense")
"""
@dataclass
class SearchResult:
    document_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    search_type: str

'''
    클래스 정의 : 검색 전략을 위한 추상 클래스
    
    메서드 정의 : 
    
        search : 검색을 수행하는 메서드
            - query : 검색 쿼리
            - n_results : 반환할 결과 개수
            - **kwargs : 전략별 추가 매개변수
                 
'''
class RetrieverStrategy(ABC):
    
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.logger = Logger.get()
        
    @abstractmethod
    def search(self, query: str, n_results: int = 5, **kwargs) -> List[SearchResult]:
        pass
    
'''
    클래스 정의 : 메타데이터 희소 리트리버 적용
    
    메서드 정의 : 
        search : 실제 검색 기능 구현
        _tokenize : 텍스트를 토큰(영어 소문자 통일/공백 기준)으로 분할
        _extract_search_terms : LLM 처리 결과에서 검색 용어 추출
        _combine_document_fields : 문서 텍스트와 메타 데이터들 결합
        _calculate_bm25_score : BM25 점수 계산
        _calculate_idf : 역문서 빈도 (IDF) 계산
        _calculate_average_doc_length : 전체 문서의 평균 길이 계산
'''
class MetadataRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        self.llm_processor = LLMQueryProcessor()
        self.chroma_manager = chroma_manager
        self.metadata_collection = self.chroma_manager._get_collection('book_meatadata')
        
        self.k1 = 1.5 # 용어 빈도 포화 파라미터
        self.b = 0.75 # 문서 길이 정규화 파라미터
        
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
         
        processed_query = self.llm_processor.process_metadata_query(query)
        search_terms = self._extract_search_terms(processed_query)
        
        if not search_terms:
            return []
        
        results = []
        
        all_docs = self.metadata_collection.get()
        
        for i, doc_id in enumerate(all_docs['ids']):
            
            metadata = all_docs['metadata'][i] if all_docs['metadatas'] else {}
            document_text = all_docs['documents'][i] if all_docs['documents'] else ""
            
            score = self._calculate_bm25_score(search_terms, document_text, metadata)
            
            if score > 0:
                result = SearchResult(
                    document_id = doc_id,
                    content = document_text,
                    metadata = metadata,
                    score = score
                )
                results.append(result)
        
        results.sort(key = lambda x: x.score, reverse=True)
        return results[:n_results]
            
    def _extract_search_terms(self, processed_query: Dict[str, Any]) -> List[str]:
        
        terms = []
        
        if processed_query.get('processed_query'):
            terms.extend(self._tokenize(str(processed_query['processed_query'])))
            
        for field in processed_query.keys:
            if processed_query.get(field):
                terms.extend(self._tokenize(str(processed_query[field]))) 
        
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
    
    def _calculate_bm25_score(self, query_terms: List[str], document_text: str, metadata: Dict) -> float:
        
        combined_text = self._combine_document_fields(document_text, metadata)
        doc_tokens = self._tokenize(combined_text)
        doc_length = len(doc_tokens)
        
        if doc_length == 0:
            return 0.0
        
        doc_term_freq = Counter(doc_tokens)
        avg_doc_length = self._calculate_average_doc_length()
        
        score = 0.0
        for term in query_terms:
            tf = doc_term_freq.get(term, 0)
            if tf == 0:
                continue
            
            idf = self._calculate_idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / avg_doc_length)
            
            score += idf * (numerator / denominator)
        
        return score
    
    def _calculate_idf(self, term: str) -> float:
        
        all_docs = self.metadata_collection.get()
        total_docs = len(all_docs['ids'])
        docs_with_term = 0
        
        for i in range(total_docs):
            metadata = all_docs['metadatas'][i] if all_docs['metadatas'] else {}
            document_text = all_docs['documents'][i] if all_docs['documents'] else ""
            combined_text = self._combine_document_fields(document_text, metadata)
            doc_tokens = self._tokenize(combined_text)
            if term in doc_tokens:
                docs_with_term += 1
        
        if docs_with_term == 0:
            return 0.0
        
        idf = math.log((total_docs - docs_with_term + 0.5) / (docs_with_term + 0.5))
        return max(0.0, idf)
    
    def _calculate_average_doc_length(self) -> float:
        
        all_docs = self.metadata_collection.get()
        total_length = 0
        total_docs = len(all_docs['ids'])
        
        for i in range(total_docs):
            metadata = all_docs['metadatas'][i] if all_docs['metadatas'] else {}
            document_text = all_docs['documents'][i] if all_docs['documents'] else ""
            combined_text = self._combine_document_fields(document_text, metadata)
            doc_tokens = self._tokenize(combined_text)
            total_length += len(doc_tokens)
        
        return total_length / total_docs if total_docs > 0 else 1.0
    
'''
    클래스 정의 : 밀집 리트리버 - 도서 요약 내용 유사도 검색
    
    메서드 정의 : 
    
        search : 임베딩 기반 유사도 검색
        # 프롬프트 추가 및 프롬프트 정제 고려

'''
class DescriptionRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        
        self.llm_processor = LLMQueryProcessor()
        self.chroma_manager = chroma_manager
        self.description_collection = self.chroma_manager._get_collection('book_description')
        
        self.embedding_manager = BookEmbeddingManager()
        self.embedding_strategy = DescriptionEmbeddingStrategy()
    
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:

        # 밀집 리트리버에 따른 프롬프트 전략 필요.
        # process_query = self.llm_processor.process_description_query(query)
        query_embeedings = self.embedding_strategy.embed_text(query)
        
        search_results = self.description_collection.query(
            query_embeddings = [query_embeedings],
            n_results = n_results,
            include = ['documents', 'metadatas', 'distances']
        )
        
        results = []
        
        if search_results['ids'] and len(search_results['ids'][0]) > 0:
            
            for i, doc_id in enumerate(search_results['ids'][0]):
                
                distance = search_results['distances'][0][i]
                similarity = 1 / (1 + distance)
                
                document_text = search_results['documents'][0][i] if search_results['documents'] else ""
                metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
                
                result = SearchResult(
                    document_id = doc_id,
                    content = document_text,
                    metadata = metadata,
                    score = similarity
                )
                
                results.append(results)
                
        return results

'''
    클래스 정의 : BaseRetriever를 상속받아 LangChain과의 호환성 설정
    
    메서드 정의 : 
        
        _get_relevant_documents : 전략 설정 및,전략 별 리트리버 실행
'''
class BookRetriever(BaseRetriever):
    
    def __init__(self, strategy: str = "metadata", ssl: bool = False):
        
        super.__init__()
        
        self.chroma_manager = ChromaDBManager(ssl=ssl, create_collections=False)
        self.strategies = {
            "metadata" : MetadataRetriever(self.chroma_manager),
            "description" : DescriptionRetriever(self.chroma_manager)
        }

        self.strategy = strategy
        
    def _get_relevant_documents(self, query, *, run_manager = None):
        
        strategy = self.strategies[self.strategy]
        results = strategy.search(query)
        
        documents = []
        
        for result in results:
            doc = Document(
                page_content=result.content,
                metadata={
                    **result.metadata,
                    "search_score": result.score,
                    "search_strategy": self.current_strategy,
                    "document_id": result.doc_id
                }
            )
            documents.append(doc)
        
        return documents
    