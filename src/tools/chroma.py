import os
import logging
import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from typing import List, Dict, Any

load_dotenv()

CHROMADB_HOST=os.environ.get('CHROMA_DB_HOST')
CHROMADB_PORT=os.environ.get('CHROMA_DB_PORT')

'''
    클래스 정의 : 크로마 연결 및 콜렉션 생성, 삭제 관리
    메서드 정의 : 
        _create_client : 크로마 연결 객체 생성
        _create_collection : 콜렉션 생성
        _get_collection : 존재하는 콜렉션 가져오기
        _delete_collection : 콜렉션 삭제
        _add_collection : 콜렉션에 데이터 추가 (추후 추가 예정)
'''
class ChromaDBManager:
    
    def __init__(self, ssl: bool = False):
        self.host = os.environ.get(CHROMADB_HOST, 'localhost')
        self.port = os.environ.get(CHROMADB_PORT, '8000')
        self.ssl = ssl
        
        self.logger = logging.getLogger(__name__)
        
        self.client = self._create_client()
        
    def _create_client(self):
        
        try:
            if self.host != 'localhost':
                self.logger.info(f"크로마DB 연결 시도: {self.host}:{self.port}")
                
                client = chromadb.HttpClient(
                    host=self.host,
                    port=int(self.port),
                    ssl=self.ssl
                )
            else:
                raise RuntimeError("localhost로는 DB에 연결할 수 없습니다.")
                
            client.heartbeat()
            self.logger.info("크로마DB 연결 성공")
            
            return client
        except Exception as e:
            self.logger.error(f"크로마 연결 오류: {e}")
            raise
            
    def _create_collection(self, collection_name: str, embedding_function=None) -> Collection:
        
        try:
            self.logger.info(f"새 컬렉션 생성 중, {collection_name}")
            
            if embedding_function:
                collection = self.client.create_collection(
                    name = collection_name,
                    embedding_function=embedding_function
                )
            else:
                collection = self.client.create_collection(name = collection_name)
        except Exception as e:
            self.logger.warning(f"컬렉션 생성 중 에러 발생 {e}")
            raise
            
        return collection
    
    def _get_collection(self, collection_name: str) -> Collection:
        
        try:
            self.logger.info(f"컬렉션 가져오는 중, {collection_name}")
            
            collection = self.client.get_collection(name=collection_name)    
            return collection
        except Exception as e:
            self.logger.error(f"컬렉션 가져오던 중 에러 발생 {e}")
            
    def _delete_collection(self, collection_name: str):
        
        try:
            self.logger.info(f"컬렉션 삭제 중..")
            self.client.delete_collection(name=collection_name)
            self.logger.info(f"컬렉션 삭제 완료! {collection_name}")
        except Exception as e:
            self.logger.warning(f"컬렉션 삭제 중 오류 발생! {e}")
            
    def _add_to_collection(self, collection_name: str, ids: List[str], 
                      embeddings: List[List[float]], documents: List[str], 
                      metadatas: List[Dict[str, Any]]) -> bool:
        
        try:
            collection = self._get_collection(collection_name=collection_name)
            if not collection:
                return False
                
            collection.add(
                ids=ids,              
                embeddings=embeddings, 
                documents=documents, 
                metadatas=metadatas 
            )
            
            self.logger.info(f"컬렉션에 {len(ids)}개 항목 추가 완료: {collection_name}")
            return True
            
        except Exception as e:
            self.logger.warning(f"컬렉션 추가 중 오류 발생: {e}")
            return False
    