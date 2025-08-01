from typing import List, Dict, Any, Union
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

from src.config.logger_config import Logger

load_dotenv()


class NoopTextSplitter:
    """
    텍스트를 분할하지 않는 전략 정의 클래스
    """

    def split_text(self, text: str) -> List[str]:
        return [text]

    def create_documents(self, texts: List[str]) -> List[Any]:
        return [Document(page_content=text) for text in texts]
    

class BookChunkingStrategy:
    """
    도서 데이터 청킹 전략 
        1. RecursiveCharacterTextSplitter
        2. Semantic Chunking
        3. NoopTextSplitter
    """
    
    def __init__(self):
        self.strategies = {
            'description' : self._create_description_splitter(),
            'description_semantic' : self._create_description_semantic_splitter(),
            'no_split' : NoopTextSplitter()
        }
        
        self.logger = Logger.get()
        
    def get_splitter(self, content_type: str) -> Union[RecursiveCharacterTextSplitter,
                                                       SemanticChunker, NoopTextSplitter]:
        """
        콘텐츠 타입에 따른 적절한 분할기 반환 ("어떤 청킹 전략을 사용해야 하는지 선택")
            
        Args: 
            content_type(str): 콘텐츠 타입

        Returns:
            Union[RecursiveCharacterTextSplitter, SemanticChunker, NoopTextSplitter]: 
                content_type에 맞는 분할기(splitter) 객체를 반환
                만약 없는 타입이면 기본 content 분할기 반환
        """

        return self.strategies.get(content_type, self.strategies['no_split'])
        
    def _create_description_splitter(self) -> RecursiveCharacterTextSplitter:
        """
        도서 요약용 재귀 청킹 전략

        chunk_size: description 컬럼의 Mean 값 삽입 (Mean은 애매함 -> Mean 값 아래는 청킹X)
        chunk_overlap: chunk_size에 30%값 삽입

        Returns: 
            RecursiveCharacterTextSplitter: chunking 객체
        """

        return RecursiveCharacterTextSplitter(
            chunk_size=110,
            chunk_overlap=25,
            length_function=len,
            separators=[". ", "다. ", "다.", "고, ", "며, ", "\n", " "]
        )
        
    def _create_description_semantic_splitter(self) -> SemanticChunker:
        """
        도서 요약용 semantic 청킹 전략

        OpenAIEmbeddings 사용하여 각 문장을 벡터로 변환
        OpenAIEmbeddings 외에 다른 전략 사용 (파라미터 확인)
        
        Returns: 
            SemanticChunker: chunking 객체
        """

        return SemanticChunker(OpenAIEmbeddings(),
                               breakpoint_threshold_type="percentile",
                                breakpoint_threshold_amount=70,)
    
    def chunks_book_data(self, book_data: Dict[str, Any], 
                         use_semantic: bool = False, no_split: bool = False) -> List[Dict[str, Any]]:
        """
        도서 데이터를 입력받아, 타입별로 청킹하여 조각 리스트로 반환

        base_metadata: 해당 데이터는 청킹 전략을 사용하지 않음

        Args:
            book_data(Dict[str, Any])
            use_semantic(bool)
            no_split(bool)

        Returns:
            List[Dict[str, Any]]: chunking 결과 반환
        """

        chunks = []
        
        # 임베딩할 컬럼
        base_metadata = {
            'isbn': book_data.get('book_isbn'),
            'title': book_data.get('book_title'),
            'author': book_data.get('book_author'),
            'category': book_data.get('book_category'),
            'pubDate': book_data.get('book_pub_date'),
            'priceSales': book_data.get('book_price_sales'),
            'bestRank': book_data.get('book_best_rank'),
            'stock': book_data.get('book_stock')
        }
        
        # metadata 청크
        metadata_text_parts = []
        if base_metadata.get('title'):
            metadata_text_parts.append(f"제목: {base_metadata['title']}")
        if base_metadata.get('author'):
            metadata_text_parts.append(f"저자: {base_metadata['author']}")
        if base_metadata.get('category'):
            metadata_text_parts.append(f"카테고리: {base_metadata['category']}")
        if base_metadata.get('pubDate'):
            metadata_text_parts.append(f"출간일: {base_metadata['pubDate']}")
        if base_metadata.get('priceSales'):
            metadata_text_parts.append(f"판매가: {base_metadata['priceSales']}")
        if base_metadata.get('bestRank'):
            metadata_text_parts.append(f"베스트순위: {base_metadata['bestRank']}")
        if base_metadata.get('stock'):
            metadata_text_parts.append(f"재고: {base_metadata['stock']}")
        
        metadata_text = " ".join(metadata_text_parts)
        
        if metadata_text:
            chunks.append({
                'text': metadata_text,
                'content_type': 'metadata',
                'chunking_strategy': 'no_split',
                'chunk_index': 0,
                **base_metadata
            })
        
        if book_data.get('book_description'):
            
            if no_split:
                splitter = self.strategies['no_split']
            else:
                strategy_key = 'description_semantic' if use_semantic else 'description'
                splitter = self.strategies[strategy_key]
            
            if isinstance(splitter, SemanticChunker):
                documents = splitter.create_documents([book_data['book_description']])
                desc_chunks = [doc.page_content for doc in documents]
            elif isinstance(splitter, RecursiveCharacterTextSplitter) or isinstance(splitter, NoopTextSplitter):
                desc_chunks = splitter.split_text(book_data['book_description'])
            else:
                desc_chunks = [book_data['book_description']]
            
            for i, chunk in enumerate(desc_chunks):
                chunks.append({
                    'text': chunk,
                    'content_type': 'description',
                    'chunking_strategy': 'no_split' if no_split else ('semantic' if use_semantic else 'recursive'),
                    'chunk_index': i,
                    'isbn' : base_metadata.get('isbn')
                })
                
        return chunks
    
    def chunks_user_question(self, question: str, user_id=None) -> List[Dict[str, Any]]:
        """
        사용자 질문을 no_split 전략으로 처리하여 임베딩용 텍스트로 변환

        Args:
            question(str): 사용자 질문
            user_id(str): 사용자 아이디
        
        Returns:
            List[Dict[str, Any]]: chunking 결과
        """
        
        chunks = []
        
        splitter = self.strategies['no_split']
        question_chunks = splitter.split_text(question)
        
        for i, chunk in enumerate(question_chunks):
            chunks.append({
                'text': chunk,
                'content_type': 'user_question',
                'chunking_strategy': 'no_split',
                'chunk_index': i,
                'user_id': user_id
            })
            
        return chunks
    
