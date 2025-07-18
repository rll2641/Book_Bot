import logging
from typing import Dict, Any, List

from chunking import BookChunkingStrategy
from embedding import BookEmbeddingManager
from chroma import ChromaDBManager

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
        self.embedding_manger = BookEmbeddingManager()
        
        self.logger = logging.getLogger(__name__)
        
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
            
            embedded_chunks = self.embedding_manger.embed_chunks(book_chunks)
            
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
                self.logger.info(f"Description 컬렉션 저장 : {len(description_chunks)}개 청크")
                
                desc_result = self.chunks_to_chromadb(
                    chunks = description_chunks,
                    collection_name = self.db_manager._get_collection('description')
                )
                result['description'] = desc_result
            
            if metadata_chunks:
                self.logger.info("Metadata 컬렉션 저장: 1개 청크")
                
                metadata_result = self.chunks_to_chromadb(
                    chunks = metadata_chunks,
                    collection_name = self.db_manager._get_collection('metadata')
                )
                result['metadata'] = metadata_result
            
            self.logger.info(
                f"도서 저장 완료 - Description: {result['description']['stored_count']}개, "
                f"Metadata: {result['metadata']['stored_count']}개"
            )
            
            result['status'] = 'success'
            result['message'] = f"총 {result['total_chunks']}개의 청크 저장 완료"
            
            return result
        
        except Exception as e:
            self.logger.error(f"도서 저장 중 오류 발생: {str(e)}")
            return {
                'status': 'error',
                'message': f"도서 저장 실패 {str(e)}",
                'total_chunks': 0
            }
    
    def chunks_to_chromadb(self, chunks: List[Dict[str, Any]], collection_name: str) -> Dict[str, Any]:
        
        try :
            collection = self.db_manager._get_collection(collection_name)
            
            if not collection :
                return {'stored_count': 0, 'status': 'error', 'message': '컬렉션 생성 실패'}
            
            ids=[]
            embeddings=[]
            documents=[]
            metadatas=[]
            
            for i, chunk in enumerate(chunk):
                
                chunk_id = f"{chunk.get('isbn', 'unknown')}_{chunk['chunk_index']}"
                ids.append(chunk_id)
                
                embeddings.append(chunk['embedding'])
    
                documents.append(chunk['text'])
                
                metadata = {k: v for k, v in chunk.items() if k not in ['embedding', 'text']}
                metadatas.append(metadata)
                
            self.db_manager._add_to_collection(collection_name, ids, embeddings, documents, metadatas)
            
            self.logger.info(f"ChromaDB 저장 완료: {len(chunks)}개 청크")
            
            return {
                'stored_count': len(chunks),
                'status': 'error',
                'collection_name': collection_name
            }
            
        except Exception as e:
            self.logger.error(f"ChromaDB 저장 실패: {str(e)}")
            
            return {
                'stored_count': 0,
                'status': 'error',
                'message': str(e)
            }