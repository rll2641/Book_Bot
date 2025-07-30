import traceback
from typing import Dict, Any, List

from src.config.logger_config import Logger
from tools.embedding.chunking import BookChunkingStrategy
from tools.embedding.embed_manager import BookEmbeddingManager 
from src.db.vector_db.chroma_manager import ChromaDBManager
from src.config.data_conversion import ChromaDBConversion
from src.model.response_model import ApiResponse
from src.model.book_models import BookResult


class VectorStore:
    """
    Vector 저장소 

    Functions: 
        save_store_book: 청킹 -> 임베딩 -> 크로마DB 저장
        chunks_to_chroma: 크로마 DB 저장
    """
    
    def __init__(self, db_manager: ChromaDBManager):
        self.db_manager = db_manager
        self.chunking_strategy = BookChunkingStrategy()
        self.embedding_manager = BookEmbeddingManager()
        
        self.logger = Logger.get()
        
    def save_store_book(self, book_data: Dict[str, Any]) -> ApiResponse[BookResult]:
        
        return self.save_store_books([book_data])
            
    def save_store_books(self, books_data:List[Dict[str, Any]], batch_size = 100) -> ApiResponse[BookResult]:
        
        total_books = len(books_data)
        self.logger.info(f"배치 처리 시작: 총 {total_books}")
        
        all_description_chunks = []
        all_metadata_chunks = []
        processed_books_count = 0
        
        try: 
            for book in books_data:
                try:
                    book_chunks = self.chunking_strategy.chunks_book_data(book)
                    
                    if not book_chunks:
                        continue
                    
                    embedded_chunks = self.embedding_manager.embed_chunks(book_chunks)
                    
                    all_description_chunks.extend([chunks for chunks in embedded_chunks if chunks.get('content_type') == 'description'])
                    all_metadata_chunks.extend([chunks for chunks in embedded_chunks if chunks.get('content_type') == 'metadata'])
                    processed_books_count += 1
                except Exception as e:
                    self.logger.error(f"책 처리 중 오류: {book.get('book_title', 'N/A') - {e}}")
            
            self.logger.info(f"총 {len(all_description_chunks)}개의 description 청크와 {len(all_metadata_chunks)}개의 metadata 청크 생성 완료.")
            
            desc_saved_count = 0
            if all_description_chunks:
                desc_result = self.chunks_to_chromadb(all_description_chunks, 'book_description')
                if desc_result['status'] == 'success':
                    desc_saved_count = desc_result['stored_count']
                else:
                    raise Exception(f"Description 청크 저장 실패: {desc_result['message']}")

            meta_saved_count = 0
            if all_metadata_chunks:
                meta_result = self.chunks_to_chromadb(all_metadata_chunks, 'book_metadata')
                if meta_result['status'] == 'success':
                    meta_saved_count = meta_result['stored_count']
                else:
                    raise Exception(f"Metadata 청크 저장 실패: {meta_result['message']}")

            total_chunks_saved = desc_saved_count + meta_saved_count
            
            book_result = BookResult.create_success(
                total_books=total_books,
                success_count=processed_books_count,
                total_chunks_saved=total_chunks_saved
            )
            return ApiResponse.success(
                content=book_result,
                message=f"총 {total_books}권 중 {processed_books_count}권 처리 완료. {total_chunks_saved}개 청크 저장."
            )

        except Exception as e:
            self.logger.error(f"배치 처리 중 심각한 오류 발생: {str(e)}")
            traceback.print_exc()
            book_result = BookResult.create_error(
                total_books=total_books,
                error_message=str(e)
            )
            return ApiResponse.error(message=f"배치 처리 중 오류 발생: {str(e)}")
                
    def chunks_to_chromadb(self, chunks: List[Dict[str, Any]], collection_name: str) -> Dict[str, Any]:
        
        try:
            self.logger.info(f"ChromaDB 저장 시작: {collection_name}")
            
            if not isinstance(collection_name, str):
                error_msg = f"컬렉션 이름이 문자열이 아닙니다: {type(collection_name)} - {collection_name}"
                self.logger.error(error_msg)
                return {'stored_count': 0, 'status': 'error', 'message': error_msg}
            
            collection = self.db_manager.get_or_create_collection(collection_name)
            
            if not collection:
                error_msg = f'컬렉션 생성/조회 실패: {collection_name}'
                self.logger.error(error_msg)
                return {'stored_count': 0, 'status': 'error', 'message': error_msg}
            
            ids = []
            embeddings = []
            documents = []
            metadatas = []
            
            for i, chunk in enumerate(chunks):
                
                chunk_id = f"{chunk.get('isbn', 'unknown')}_{i}"
                ids.append(chunk_id)
                
                if 'embedding' not in chunk:
                    error_msg = f"청크에 임베딩이 없습니다: {chunk.get('content_type')} - {chunk.get('text', '')[:50]}"
                    self.logger.error(error_msg)
                    return {'stored_count': 0, 'status': 'error', 'message': error_msg}
                
                embeddings.append(chunk['embedding'])
                documents.append(chunk['text'])
                
                converted_metadata = ChromaDBConversion.conversion_metadata(chunk)
                metadatas.append(converted_metadata)
            
            self.logger.info(f"ChromaDB에 {len(chunks)}개 청크 저장 중... (컬렉션: {collection_name})")
            success = self.db_manager._add_to_collection(collection_name, ids, embeddings, documents, metadatas)
            
            if success:
                self.logger.info(f"ChromaDB 저장 완료: {len(chunks)}개 청크 -> {collection_name}")
                
                return {
                    'stored_count': len(chunks),
                    'status': 'success',
                    'collection_name': collection_name
                }
            else:
                error_msg = f'ChromaDB 저장 실패: {collection_name}'
                self.logger.error(error_msg)
                return {
                    'stored_count': 0,
                    'status': 'error',
                    'message': error_msg
                }
            
        except Exception as e:
            self.logger.error(f"ChromaDB 저장 실패: {str(e)}")
            traceback.print_exc()
            
            return {
                'stored_count': 0,
                'status': 'error',
                'message': str(e)
            }
        
