import os
import time
import chromadb
from chromadb.api.models.Collection import Collection
from src.config.logger_config import Logger
from typing import List, Dict, Any

'''
    클래스 정의 : 크로마 연결 및 컬렉션 생성, 삭제 관리
    메서드 정의 : 
        _initialize_collections : 초기 실행 시 기본 컬렉션들을 생성하는 메서드
        _create_client : 크로마 연결 객체 생성
        _create_collection : 컬렉션 생성
        _get_collection : 존재하는 컬렉션 가져오기
        _delete_collection : 콜렉션 삭제
        _add_collection : 컬렉션에 데이터 추가
        get_or_create_collection : 컬렉션 가져오기 또는 생성
        list_collections : 현재 존재하는 컬렉션 가져오기
        vieww_collection_data : 특정 컬렉션의 데이터 조회
        delete_collection_all_data : 특정 컬렉션의 모든 데이터 삭제
        
        추후 추가 예정
        중복 데이터 확인
        특정 isbn 삭제
'''
class ChromaDBManager:
    
    def __init__(self, ssl: bool = False, create_collections: bool = True):
        self.host = "3.34.134.19"
        self.port = 8000
        self.ssl = ssl
        
        self.logger = Logger.get()
        
        self.client = self._create_client()
        
        self.DEFAULT_COLLECTIONS = [
            'book_description',
            'book_metadata', 
            'user_question'
        ]
        
        if create_collections:
            self._initialize_collections()
            

    def _initialize_collections(self):
        self.logger.info("기본 컬렉션 초기화 시작")
        
        for collection_name in self.DEFAULT_COLLECTIONS:
            try:
                collection = self.get_or_create_collection(collection_name)
                if collection:
                    self.logger.info(f"컬렉션 준비 완료: {collection_name}")
                else:
                    self.logger.error(f"컬렉션 준비 실패: {collection_name}")
                    
            except Exception as e:
                self.logger.error(f"컬렉션 초기화 실패: {collection_name}, 오류: {e}")
        
        self.logger.info("기본 컬렉션 초기화 완료")
    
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
            self.logger.info(f"새 컬렉션 생성 중: {collection_name}")
            
            if embedding_function:
                collection = self.client.create_collection(
                    name=collection_name,
                    embedding_function=embedding_function
                )
            else:
                collection = self.client.create_collection(name=collection_name)
                
            self.logger.info(f"컬렉션 생성 완료: {collection_name}")
            return collection
            
        except Exception as e:
            self.logger.warning(f"컬렉션 생성 중 에러 발생: {e}")
            raise
    
    def _get_collection(self, collection_name: str) -> Collection:
        
        try:
            self.logger.debug(f"컬렉션 가져오는 중: {collection_name}")
            
            collection = self.client.get_collection(name=collection_name)    
            return collection
            
        except Exception as e:
            self.logger.debug(f"컬렉션 가져오던 중 에러 발생: {e}")
            return None
    
    def get_or_create_collection(self, collection_name: str, embedding_function=None) -> Collection:

        try:
            collection = self._get_collection(collection_name)
            if collection:
                self.logger.debug(f"기존 컬렉션 사용: {collection_name}")
                return collection
            
            self.logger.info(f"컬렉션이 없어 새로 생성: {collection_name}")
            return self._create_collection(collection_name, embedding_function)
            
        except Exception as e:
            self.logger.error(f"컬렉션 가져오기/생성 실패: {collection_name}, 오류: {e}")
            raise
            
    def _delete_collection(self, collection_name: str):
        
        try:
            self.logger.info(f"컬렉션 삭제 중: {collection_name}")
            self.client.delete_collection(name=collection_name)
            self.logger.info(f"컬렉션 삭제 완료: {collection_name}")
        except Exception as e:
            self.logger.warning(f"컬렉션 삭제 중 오류 발생: {e}")
            
    def _add_to_collection(self, collection_name: str, ids: List[str], 
                      embeddings: List[List[float]], documents: List[str], 
                      metadatas: List[Dict[str, Any]]) -> bool:
        
        try:
            collection = self.get_or_create_collection(collection_name)
            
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
    
    def list_collections(self) -> List[str]:
       
        try:
            collections = self.client.list_collections()
            collection_names = [col.name for col in collections]
            self.logger.info(f"현재 컬렉션 목록: {collection_names}")
            return collection_names
        except Exception as e:
            self.logger.error(f"컬렉션 목록 조회 실패: {e}")
            return []
        
    def view_collection_data(self, collection_name: str, limit: int = 1):
    
        self.logger.info(f"\n컬렉션 '{collection_name}' 데이터:")
        self.logger.info("=" * 60)
        
        try:
            collection = self._get_collection(collection_name)
            if not collection:
                self.logger.error(f"컬렉션 '{collection_name}'을 찾을 수 없습니다.")
                return
            
            total_count = collection.count()
            self.logger.info(f"총 데이터 개수: {total_count}개")
            
            if total_count == 0:
                self.logger.info("  데이터가 없습니다.")
                return
            
            # 임베딩도 포함해서 조회
            results = collection.get(
                limit=limit, 
                include=["metadatas", "documents", "embeddings"]
            )
            
            # 임베딩 확인 (numpy 배열 처리)
            embeddings = results.get('embeddings')
            if embeddings is not None and len(embeddings) > 0:
                first_embedding = embeddings[0]
                if first_embedding is not None and len(first_embedding) > 0:
                    self.logger.info(f"임베딩 상태: 정상 (차원: {len(first_embedding)})")
                    self.logger.info(f"임베딩 샘플: {first_embedding[:5]}")
                else:
                    self.logger.error("첫 번째 임베딩이 비어있습니다!")
            else:
                self.logger.error("임베딩 데이터가 없습니다!")
            
            # 결과 요약
            self.logger.info(f"조회된 데이터 개수: {len(results.get('ids', []))}")
            
            return results
        
        except Exception as e:
            self.logger.error(f"데이터 조회 중 오류: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def delete_collection_all_data(self, collection_name: str):
        
        try:
            collection = self._get_collection(collection_name)
            
            if not collection:
                self.logger.error(f"컬렉션 {collection_name}을 찾을 수 없습니다.")
                return
            
            count_data = collection.count()
            
            if count_data == 0:
                self.logger.info(f"삭제할 데이터가 없습니다.")
                return
            
            all_data = collection.get()
            
            if all_data['ids']:
                collection.delete(ids=all_data['ids'])
                self.logger.info(f"{collection_name} 데이터 삭제 완료 : {len(all_data['ids'])}개")
                return
            
        except Exception as e:
            self.logger.error(f"삭제 중 오류 발생: {e}")
    
if __name__ == "__main__":

    manager = ChromaDBManager()
    description = manager.view_collection_data('book_description') 
    metadata = manager.view_collection_data('book_metadata')
    
    print(description)
    
    # manager.delete_collection_all_data('book_metadata')
    # manager.delete_collection_all_data('book_description')