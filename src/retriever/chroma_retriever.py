from src.tools.chroma_manager import ChromaDBManager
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
                normalized_date = self._normalize_date_string(filters.pub_date_after)
                
                and_conditions.append({"pubDate": {"$gte": normalized_date}})
                self.logger.info(f"pub_date_after 필터 적용: {normalized_date}")
                
            if hasattr(filters, 'pub_date_before') and filters.pub_date_before:
                normalized_date = self._normalize_date_string(filters.pub_date_before)
                
                if normalized_date.endswith("T00:00:00"):
                    normalized_date = normalized_date.replace("T00:00:00", "T23:59:59")
                and_conditions.append({"pubDate": {"$lte": normalized_date}})
                self.logger.info(f"pub_date_before 필터 적용: {normalized_date}")
            
            if hasattr(filters, 'min_best_rank') and hasattr(filters, 'max_best_rank'):
                if filters.min_best_rank:
                    and_conditions.append({"bestRank": {"$gte": filters.min_best_rank}})
                if filters.max_best_rank:
                    and_conditions.append({"bestRank": {"$lte": filters.max_best_rank}})
            
            if hasattr(filters, 'min_stock') and filters.min_stock:
                and_conditions.append({"stock": {"$gte": filters.min_stock}})
            
            if hasattr(filters, 'title_keywords') and filters.title_keywords:
                title_conditions = []
                for keyword in filters.title_keywords:

                    title_conditions.append({"title": {"$contains": keyword}})
                
                if title_conditions:
                    if len(title_conditions) == 1:
                        and_conditions.append(title_conditions[0])
                    else:
                        and_conditions.append({"$or": title_conditions})
                self.logger.info(f"title_keywords 필터 적용: {filters.title_keywords}")
            
            if hasattr(filters, 'author_keywords') and filters.author_keywords:
                author_conditions = []
                for keyword in filters.author_keywords:
                    author_conditions.append({"author": {"$contains": keyword}})
                
                if author_conditions:
                    if len(author_conditions) == 1:
                        and_conditions.append(author_conditions[0])
                    else:
                        and_conditions.append({"$or": author_conditions})
                self.logger.info(f"author_keywords 필터 적용: {filters.author_keywords}")
            
            if hasattr(filters, 'category_keywords') and filters.category_keywords:
                category_conditions = []
                for keyword in filters.category_keywords:
                    category_conditions.append({"category": {"$contains": keyword}})
                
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
                n_results=n_results,
                where=where_conditions if where_conditions else None,
                include=['documents', 'metadatas', 'distances']
            )
        except Exception as e:
            self.logger.error(f"ChromaDB 쿼리 실행 실패: {e}")

            self.logger.info("필터 없이 재시도")
            search_results = self.metadata_collection.query(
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
                
                if filters and hasattr(filters, 'pub_date_after') and filters.pub_date_after:
                    pub_date = metadata.get('pubDate', '')
                    if pub_date:
                        normalized_filter_date = self._normalize_date_string(filters.pub_date_after)
                        if pub_date < normalized_filter_date:
                            self.logger.debug(f"후처리로 제외: {pub_date} < {normalized_filter_date}")
                            continue
                
                result = SearchResult(
                    document_id=doc_id,
                    content=document_text,
                    metadata=metadata,
                    score=similarity,
                    search_type="filtered_dense" if where_conditions else "dense"
                )
                
                results.append(result)
        else:
            self.logger.warning(f"검색 결과 없음. 조건: {where_conditions}")
        
        if results and filters and hasattr(filters, 'pub_date_after'):
            results.sort(key=lambda x: x.metadata.get('pubDate', ''), reverse=True)
        
        return results
    
class DescriptionRetriever(RetrieverStrategy):
    
    def __init__(self, chroma_manager: ChromaDBManager):
        super().__init__('book_description')
        self.chroma_manager = chroma_manager
        self.description_collection = self.chroma_manager._get_collection(self.collection_name)
    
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