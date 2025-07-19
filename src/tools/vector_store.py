import traceback
from src.config.logger_config import Logger
from typing import Dict, Any, List
from src.tools.chunking import BookChunkingStrategy
from src.tools.embed_manager import BookEmbeddingManager 
from src.tools.chroma_manager import ChromaDBManager
from src.config.data_conversion import ChromaDBConversion

'''
    클래스 정의 : 벡터 저장소 
    메서드 정의 : 
        save_store_book : 청킹 -> 임베딩 -> 크로마DB 저장
        chunks_to_chroma : 크로마 DB 저장
'''

class VectorStore:
    
    def __init__(self, db_manager: ChromaDBManager):
        self.db_manager = db_manager
        self.chunking_strategy = BookChunkingStrategy()
        self.embedding_manager = BookEmbeddingManager()
        
        self.logger = Logger.get()
        
    def save_store_book(self, book_data: Dict[str, Any]) -> Dict[str, Any]:
        
        try:
            book_chunks = self.chunking_strategy.chunks_book_data(
                book_data=book_data,
                use_semantic=False,
                no_split=False
            )
            
            if not book_chunks:
                self.logger.warning("청킹 결과가 없습니다.")
                return {'status': 'error', 'message': '청킹 결과가 없습니다.'}
            
            embedded_chunks = self.embedding_manager.embed_chunks(book_chunks)
            
            description_chunks = [chunk for chunk in embedded_chunks if chunk.get('content_type') == 'description']
            metadata_chunks = [chunk for chunk in embedded_chunks if chunk.get('content_type') == 'metadata']
            
            self.logger.info("크로마 DB 저장 시작")
            
            # JSON 형태로 반환
            result = {
                'description': {'stored_count': 0, 'status': 'skipped'},
                'metadata': {'stored_count': 0, 'status': 'skipped'},
                'total_chunks': len(embedded_chunks)
            }
            
            if description_chunks:
                self.logger.info(f"book_description 컬렉션 저장: {len(description_chunks)}개 청크")
                
                desc_result = self.chunks_to_chromadb(
                    chunks=description_chunks,
                    collection_name='book_description'
                )
                result['description'] = desc_result
            
            if metadata_chunks:
                self.logger.info(f"book_metadata 컬렉션 저장: {len(metadata_chunks)}개 청크")
                
                metadata_result = self.chunks_to_chromadb(
                    chunks=metadata_chunks,
                    collection_name='book_metadata'
                )
                result['metadata'] = metadata_result
            
            self.logger.info(
                f"도서 저장 완료 - book_description: {result['description']['stored_count']}개, "
                f"book_metadata: {result['metadata']['stored_count']}개"
            )
            
            result['status'] = 'success'
            result['message'] = f"총 {result['total_chunks']}개의 청크 저장 완료"
            
            return result
        
        except Exception as e:
            self.logger.error(f"도서 저장 중 오류 발생: {str(e)}")
            traceback.print_exc()
            return {
                'status': 'error',
                'message': f"도서 저장 실패: {str(e)}",
                'total_chunks': 0
            }
    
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