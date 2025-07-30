from typing import List
from langchain.schema import Document
from langchain.schema.retriever import BaseRetriever
import requests

from db.vector_db.chroma_manager import ChromaDBManager


# TODO: 삭제하기
class SimpleChromaDBRetriever(BaseRetriever):
    """
    Retriever 개념 및 역할
    벡터 공간에서의 근접성(유사도) 검색.
    유사한 벡터(문서)가 여러 개 나오면 상위 N개를 뽑아 리턴.
    사용자의 원래 질문을 더 구체적이고 풍부하게 보강/ 정제
    """

    def __init__(self, collection_name: str, n_results: int = 5):
        """
        ChromaDB 리트리버 초기화

        Args:
            collection_name: ChromaDB 컬렉션 이름
            n_results: 검색 결과 개수
        """
        super().__init__()

        self._collection_name = collection_name
        self._n_results = n_results

        # ChromaDB 매니저 초기화
        try:
            self._chroma_manager = ChromaDBManager(ssl=False, create_collections=False)
            print(f"✅ ChromaDB 매니저 초기화 성공")
        except Exception as e:
            print(f"❌ ChromaDB 매니저 초기화 실패: {e}")
            raise

    def select_vectorDB(self, question):
        results = self._get_relevant_documents(question)
        page_contents = list()

        for i, doc in enumerate(results, 1):
            score = doc.metadata.get("similarity_score", 0.0)
            print(f"[{i}] 유사도: {score:.4f}\n내용: {doc.page_content}\n")
            page_contents.append(doc.page_content)

        return page_contents


    def _get_relevant_documents(
            self,
            query: str
    ) -> List[Document]:
        """쿼리에 관련된 문서들을 검색"""
        try:
            # 컬렉션 가져오기 = 관계형 DB 같은곳에서 테이블 가져오기
            collection = self._chroma_manager.get_or_create_collection(self._collection_name)
            if not collection:
                print(f"❌ 컬렉션 '{self._collection_name}'을 찾을 수 없습니다")
                return []

            if collection.count() == 0:
                print(f"⚠️ 컬렉션 '{self._collection_name}'에 데이터가 없습니다")
                return []

            # 쿼리 임베딩 생성 (E5 모델용 prefix 추가)
            response = requests.post("http://localhost:8000/embed-question", 
                            json={"question": query})
            query_embedding = response.json()["embedding"]

            # ChromaDB에서 검색
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=self._n_results,
                include=['documents', 'metadatas', 'distances']
            )

            # LangChain Document 객체로 변환
            documents = []
            if results['documents'] and results['documents'][0]:
                for i, doc_content in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    distance = results['distances'][0][i] if results['distances'] else 0

                    # 메타데이터에 유사도 점수 추가
                    metadata['similarity_score'] = 1 - distance
                    metadata['distance'] = distance

                    # Document 객체 생성
                    document = Document(
                        page_content=doc_content,
                        metadata=metadata
                    )
                    documents.append(document)

            print(f"🔍 '{query}' 검색 완료: {len(documents)}개 문서 발견")
            return documents

        except Exception as e:
            print(f"❌ 문서 검색 중 오류: {e}")
            import traceback
            traceback.print_exc()
            return []
        