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
    
    def search(self, query: str, n_results: int = 5) -> List[SearchResult]:
            
        response = requests.post("http://localhost:8000/embed-question", 
                               json={"question": query})
        query_embeddings = response.json()["embedding"]
        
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
                
                result = SearchResult(
                    document_id=doc_id,
                    content=document_text,
                    metadata=metadata,
                    score=similarity,
                    search_type="dense"
                )
                
                results.append(result)
                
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