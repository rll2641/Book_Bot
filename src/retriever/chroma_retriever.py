from src.db.chroma_manager import ChromaDBManager
from src.config.logger_config import Logger
from typing import Any, List, Dict
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from src.model.retriever_models import *
from abc import ABC, abstractmethod
from dataclasses import dataclass
import requests
from datetime import datetime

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

# class ColumnMappingRetriever(RetrieverStrategy):
    
#     def __init__(self, chroma_manger: ChromaDBManager):
#         super().__init__('column_mapping')
#         self.chroma_manager = chroma_manger
#         self.column_mapping_collection = self.chroma_manager._get_collection(self.collection_name)
    
#     def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
        
#         response = requests.post("http://localhost:8000/embed-question", 
#                             json={"question": query})
        
#         query_embeddings = response.json()["embedding"]

#         search_results = self.column_mapping_collection.query(
#             query_embeddings=[query_embeddings],
#             n_results=n_results,
#             include=['documents', 'metadatas', 'distances']
#         )
        
#         results = []
        
#         if search_results['ids'] and len(search_results['ids'][0]) > 0:
#             for i, doc_id in enumerate(search_results['ids'][0]):
#                 distance = search_results['distances'][0][i]
#                 similarity = 1 / (1 + distance)
                
#                 document_text = search_results['documents'][0][i] if search_results['documents'] else ""
#                 desc_metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
                
#                 final_metadata = {
#                     'title': book_metadata.get('title', '제목 없음'),
#                     'author': book_metadata.get('author', '저자 미상'),
#                     'price': book_metadata.get('priceSales', book_metadata.get('price', '가격 정보 없음')),
#                     'category': book_metadata.get('category', '카테고리 없음'),
#                     'pub_date': book_metadata.get('pubDate', '출간일 없음'),
#                     'isbn': isbn,
#                     'description': document_text,
#                     'content_type': desc_metadata.get('content_type', 'description'),
#                     'chunk_index': desc_metadata.get('chunk_index', 0),
#                     'search_score': similarity,
#                     'search_type': 'dense'
#                 }
                
#                 result = SearchResult(
#                     document_id=doc_id,
#                     content=document_text,
#                     metadata=final_metadata,
#                     score=similarity,
#                     search_type="dense"
#                 )
                
#                 results.append(result)
                
#         return results    
        

class MetadataRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('book_metadata')
        self.chroma_manager = chroma_manager
        self.metadata_collection = self.chroma_manager._get_collection(self.collection_name)
    
    def _normalize_date_string(self, date_str: str) -> str:
        if not date_str:
            return ""
        
        if len(date_str) == 10 and 'T' not in date_str:
            return date_str + "T00:00:00"
        
        return date_str
    
    def search(self, query: str, n_results: int = 5, filters=None) -> List[SearchResult]:
    
        response = requests.post("http://localhost:8000/embed-question", 
                            json={"question": query})
        query_embeddings = response.json()["embedding"]
        
        where_conditions = {}
        and_conditions = []
        
        if filters:
        
            if hasattr(filters, 'min_price') and hasattr(filters, 'max_price'):
                if filters.min_price and filters.max_price:
                    and_conditions.extend([
                        {"priceSales": {"$gte": filters.min_price}},
                        {"priceSales": {"$lte": filters.max_price}}
                    ])
                elif filters.min_price:
                    and_conditions.append({"priceSales": {"$gte": filters.min_price}})
                elif filters.max_price:
                    and_conditions.append({"priceSales": {"$lte": filters.max_price}})
            
            if hasattr(filters, 'pub_date_after') and filters.pub_date_after:
                self.logger.info(f"pub_date_after 필터는 후처리에서 적용: {filters.pub_date_after}")
                
            if hasattr(filters, 'pub_date_before') and filters.pub_date_before:
                self.logger.info(f"pub_date_before 필터는 후처리에서 적용: {filters.pub_date_before}")
            
            if hasattr(filters, 'min_best_rank') and hasattr(filters, 'max_best_rank'):
                if filters.min_best_rank:
                    and_conditions.append({"bestRank": {"$gte": filters.min_best_rank}})
                if filters.max_best_rank:
                    and_conditions.append({"bestRank": {"$lte": filters.max_best_rank}})
            
            if hasattr(filters, 'min_stock') and filters.min_stock:
                and_conditions.append({"stock": {"$gte": filters.min_stock}})
            
            if hasattr(filters, 'title_keywords') and filters.title_keywords:
                self.logger.info(f"title_keywords 필터는 후처리에서 적용: {filters.title_keywords}")
            
            if hasattr(filters, 'author_keywords') and filters.author_keywords:
                self.logger.info(f"author_keywords 필터는 후처리에서 적용: {filters.author_keywords}")
            
            if hasattr(filters, 'category_keywords') and filters.category_keywords:

                category_conditions = []
                for keyword in filters.category_keywords:
                    category_conditions.append({"category": {"$eq": keyword}})
                
                if category_conditions:
                    if len(category_conditions) == 1:
                        and_conditions.append(category_conditions[0])
                    else:
                        and_conditions.append({"$or": category_conditions})
                self.logger.info(f"category_keywords 필터 적용: {filters.category_keywords}")
        
        if and_conditions:
            if len(and_conditions) == 1:
                where_conditions = and_conditions[0]
            else:
                where_conditions = {"$and": and_conditions}
        
        self.logger.info(f"최종 where 조건: {where_conditions}")
        
        try:
            search_results = self.metadata_collection.query(
                query_embeddings=[query_embeddings],
                n_results=n_results * 3,
                where=where_conditions if where_conditions else None,
                include=['documents', 'metadatas', 'distances']
            )
        except Exception as e:
            self.logger.error(f"ChromaDB 쿼리 실행 실패: {e}")

            self.logger.info("필터 없이 재시도")
            search_results = self.metadata_collection.query(
                query_embeddings=[query_embeddings],
                n_results=n_results * 3,
                include=['documents', 'metadatas', 'distances']
            )
        
        results = []
        if search_results['ids'] and len(search_results['ids'][0]) > 0:
            for i, doc_id in enumerate(search_results['ids'][0]):
                distance = search_results['distances'][0][i]
                similarity = 1 / (1 + distance)
                
                document_text = search_results['documents'][0][i] if search_results['documents'] else ""
                metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
                
                should_include = True
                
                if filters and hasattr(filters, 'title_keywords') and filters.title_keywords:
                    title = metadata.get('title', '').lower()
                    title_match = any(keyword.lower() in title for keyword in filters.title_keywords)
                    if not title_match:
                        should_include = False
                        continue
                
                if filters and hasattr(filters, 'author_keywords') and filters.author_keywords:
                    author = metadata.get('author', '').lower()
                    author_match = any(keyword.lower() in author for keyword in filters.author_keywords)
                    if not author_match:
                        should_include = False
                        continue
                
                if filters and hasattr(filters, 'pub_date_after') and filters.pub_date_after:
                    pub_date = metadata.get('pubDate', '')
                    if pub_date:
                        normalized_filter_date = self._normalize_date_string(filters.pub_date_after)
                        normalized_pub_date = self._normalize_date_string(pub_date)
                        if normalized_pub_date < normalized_filter_date:
                            self.logger.debug(f"후처리로 제외 (날짜): {normalized_pub_date} < {normalized_filter_date}")
                            should_include = False
                            continue
                
                if filters and hasattr(filters, 'pub_date_before') and filters.pub_date_before:
                    pub_date = metadata.get('pubDate', '')
                    if pub_date:
                        normalized_filter_date = self._normalize_date_string(filters.pub_date_before)
                        if normalized_filter_date.endswith("T00:00:00"):
                            normalized_filter_date = normalized_filter_date.replace("T00:00:00", "T23:59:59")
                        normalized_pub_date = self._normalize_date_string(pub_date)
                        if normalized_pub_date > normalized_filter_date:
                            self.logger.debug(f"후처리로 제외 (날짜): {normalized_pub_date} > {normalized_filter_date}")
                            should_include = False
                            continue
                
                if should_include:
                    result = SearchResult(
                        document_id=doc_id,
                        content=document_text,
                        metadata=metadata,
                        score=similarity,
                        search_type="filtered_dense" if where_conditions else "dense"
                    )
                    results.append(result)
                
                if len(results) >= n_results:
                    break
        else:
            self.logger.warning(f"검색 결과 없음. 조건: {where_conditions}")
        
        if results and filters and hasattr(filters, 'pub_date_after'):
            results.sort(key=lambda x: x.metadata.get('pubDate', ''), reverse=True)
        
        return results[:n_results]
    
class DescriptionRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('book_description')
        self.chroma_manager = chroma_manager
        self.description_collection = self.chroma_manager._get_collection(self.collection_name)
        self.metadata_collection = self.chroma_manager._get_collection('book_metadata')
    
    def _get_book_metadata_by_isbn(self, isbn: str) -> Dict[str, Any]:
        try:
            metadata_results = self.metadata_collection.get(
                where={"isbn": {"$eq": isbn}},
                include=['documents', 'metadatas']
            )
            
            if metadata_results['ids'] and len(metadata_results['ids']) > 0:
                metadata = metadata_results['metadatas'][0] if metadata_results['metadatas'] else {}
                self.logger.debug(f"ISBN {isbn}에 대한 메타데이터 조회 성공: {metadata.get('title', 'N/A')}")
                return metadata
            else:
                self.logger.warning(f"ISBN {isbn}에 대한 메타데이터를 찾을 수 없음")
                return {}
                
        except Exception as e:
            self.logger.error(f"ISBN {isbn} 메타데이터 조회 중 오류: {e}")
            return {}
    
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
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
                desc_metadata = search_results['metadatas'][0][i] if search_results['metadatas'] else {}
                
                isbn = desc_metadata.get('isbn', '')
                
                book_metadata = self._get_book_metadata_by_isbn(isbn) if isbn else {}
                
                final_metadata = {
                    'title': book_metadata.get('title', '제목 없음'),
                    'author': book_metadata.get('author', '저자 미상'),
                    'price': book_metadata.get('priceSales', book_metadata.get('price', '가격 정보 없음')),
                    'category': book_metadata.get('category', '카테고리 없음'),
                    'pub_date': book_metadata.get('pubDate', '출간일 없음'),
                    'isbn': isbn,
                    'description': document_text,
                    'content_type': desc_metadata.get('content_type', 'description'),
                    'chunk_index': desc_metadata.get('chunk_index', 0),
                    'search_score': similarity,
                    'search_type': 'dense'
                }
                
                result = SearchResult(
                    document_id=doc_id,
                    content=document_text,
                    metadata=final_metadata,
                    score=similarity,
                    search_type="dense"
                )
                
                results.append(result)
                
        return results

class HybridRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('hybrid')
        self.metadata_retriever = MetadataRetriever(chroma_manager)
        self.description_retriever = DescriptionRetriever(chroma_manager)
    
    def search(self, query: str, n_results: int = 5, filters=None, 
               metadata_weight: float = 0.6, description_weight: float = 0.4) -> List[SearchResult]:
        
        extended_results = max(n_results * 2, 10)
        
        metadata_results = self.metadata_retriever.search(
            query=query, 
            n_results=extended_results,
            filters=filters
        )
        
        description_results = self.description_retriever.search(
            query=query, 
            n_results=extended_results
        )
        
        combined_results = {}
        
        for result in metadata_results:
            isbn = result.metadata.get('isbn', result.document_id)
            adjusted_score = result.score * metadata_weight
            result.score = adjusted_score
            result.search_type = "hybrid_metadata"
            combined_results[isbn] = result
        
        for result in description_results:
            isbn = result.metadata.get('isbn', result.document_id)
            adjusted_score = result.score * description_weight
            
            if isbn in combined_results:
                combined_results[isbn].score += adjusted_score
                combined_results[isbn].search_type = "hybrid_combined"
                if len(result.content) > len(combined_results[isbn].content):
                    combined_results[isbn].content = result.content
            else:
                result.score = adjusted_score
                result.search_type = "hybrid_description"
                combined_results[isbn] = result
        
        sorted_results = sorted(combined_results.values(), key=lambda x: x.score, reverse=True)
        return sorted_results[:n_results]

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
            "description": DescriptionRetriever(self.chroma_manager),
            "hybrid": HybridRetriever(self.chroma_manager)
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