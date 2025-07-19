import traceback
import time
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
from typing import Dict, Any, List
from src.config.logger_config import Logger
from src.db.db_pool import DBPool
from src.tools.chroma_manager import ChromaDBManager
from src.tools.vector_store import VectorStore

'''
    클래스 정의 : MySQL 데이터 -> ChroamaDB 데이터 이관 파이프라인
    
    메서드 정의 : 
        fetch_books_from_mysql : Mysql에서 도서 정보 가져오기
        process_single_book : 단일 도서에 대한 데이터 이관
        process_all_book : 모든 도서에 대한 데이터 이관
'''
class BookVectorPipeline:
    
    def __init__(self):
        self.db_pool = DBPool()
        self.chroma_manager = ChromaDBManager()
        self.vector_store = VectorStore(self.chroma_manager)
        self.logger = Logger.get()
        
    def fetch_books_from_mysql(self, limit: int = None) -> List[Dict[str, Any]]:
        
        try:
            connection = self.db_pool.get_connection()
            cursor = connection.cursor(dictionary=True)
            
            query = """
            SELECT 
                book_isbn,
                book_title,
                book_author,
                book_category,
                book_pub_date,
                book_price_sales,
                book_best_rank,
                book_stock,
                book_description
            FROM BOOKS
            ORDER BY book_id
            LIMIT 30000
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor.execute(query)
            books = cursor.fetchall()
            
            self.logger.info(f"MySQL에서 {len(books)}권의 도서 데이터 조회 완료")
            
            return books
            
        except Exception as e:
            self.logger.error(f"MySQL 조회 중 오류 발생: {str(e)}")
            raise
        finally:
            if 'cursor' in locals():
                cursor.close()
            if 'connection' in locals():
                connection.close()
    
    def process_single_book(self, book_data: Dict[str, Any]) -> Dict[str, Any]:

        try:
            self.logger.info(f"도서 처리 시작: {book_data.get('book_title', 'Unknown')}")
            
            result = self.vector_store.save_store_book(book_data)
            
            if result['status'] == 'success':
                self.logger.info(f"도서 처리 완료: {book_data.get('book_title', 'Unknown')}")
            else:
                self.logger.error(f"도서 처리 실패: {result['message']}")
                
            return result
            
        except Exception as e:
            self.logger.error(f"도서 처리 중 오류 발생: {str(e)}")
            return {
                'status': 'error',
                'message': str(e),
                'book_title': book_data.get('book_title', 'Unknown')
            }
    
    def process_all_books(self, limit: int = None) -> Dict[str, Any]:
        
        try:
            books = self.fetch_books_from_mysql(limit)
            
            if not books:
                return {
                    'status': 'error',
                    'message': '처리할 도서가 없습니다.',
                    'total_books': 0,
                    'success_count': 0,
                    'error_count': 0
                }
            
            results = {
                'total_books': len(books),
                'success_count': 0,
                'error_count': 0,
                'details': []
            }
            
            for book in books:
                try:
                    result = self.process_single_book(book)
                    
                    if result['status'] == 'success':
                        results['success_count'] += 1
                    else:
                        results['error_count'] += 1
                    
                    results['details'].append({
                        'book_title': book.get('book_title', 'Unknown'),
                        'book_isbn': book.get('book_isbn', 'Unknown'),
                        'status': result['status'],
                        'message': result.get('message', ''),
                        'chunks_stored': result.get('total_chunks', 0)
                    })
                    
                except Exception as e:
                    results['error_count'] += 1
                    results['details'].append({
                        'book_title': book.get('book_title', 'Unknown'),
                        'book_isbn': book.get('book_isbn', 'Unknown'),
                        'status': 'error',
                        'message': str(e),
                        'chunks_stored': 0
                    })
                    self.logger.error(f"도서 처리 중 예외 발생: {str(e)}")
            
            results['status'] = 'success' if results['error_count'] == 0 else 'partial_success'
            results['message'] = f"총 {results['total_books']}권 중 {results['success_count']}권 성공, {results['error_count']}권 실패"
            
            self.logger.info(results['message'])
            
            return results
            
        except Exception as e:
            self.logger.error(f"전체 처리 중 오류 발생: {str(e)}")
            return {
                'status': 'error',
                'message': str(e),
                'total_books': 0,
                'success_count': 0,
                'error_count': 0
            }

def main():
    
    logger = Logger.get()
    
    try:
        start_time = time.time()
        
        pipeline = BookVectorPipeline()
        
        logger.info("도서 벡터화 파이프라인 시작")
        results = pipeline.process_all_books()
        
        end_time = time.time()
        
        print("\n=== 처리 결과 ===")
        print(f"상태: {results['status']}")
        print(f"메시지: {results['message']}")
        print(f"총 도서 수: {results['total_books']}")
        print(f"성공: {results['success_count']}")
        print(f"실패: {results['error_count']}")
        elapsed_time = end_time - start_time
        print(f"코드 실행에 걸린 총 시간: {elapsed_time:.4f}초")
        
        if results.get('details'):
            print("\n=== 상세 결과 ===")
            for detail in results['details']:
                print(f"- {detail['book_title']}: {detail['status']} ({detail['chunks_stored']} chunks)")
                if detail['status'] == 'error':
                    print(f"  오류: {detail['message']}")
        
    except Exception as e:
        logger.error(f"메인 실행 중 오류 발생: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()