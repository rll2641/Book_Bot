import traceback
import time
import torch
import argparse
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
    
    def process_books_in_batches(self, batch_size: int = 1000, limit: int = None) -> Dict[str, Any]:
        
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
            
            self.logger.info(f"배치 처리 시작: 총 {len(books)}권, 배치 크기 : {batch_size}")
            
            results = self.vector_store.save_store_books(books, batch_size)
            
            self.logger.info(f"배치 처리 완료: {results['message']}")
            
            return results
        
        except Exception as e:
            self.logger.error(f"배치 처리 중 오류 발생: {str(e)}")
            return {
                'status': 'error',
                'message': str(e),
                'total_books': 0,
                'success_count': 0,
                'error_count': 0
            }
    
def main():
    
    parser = argparse.ArgumentParser(description='도서 벡터화 파이프라인')
    parser.add_argument('--batch-size', type=int, default=1, help='배치 처리 크기 (기본값:1, 단일 처리)')
    parser.add_argument('--limit', type=int, default=None, help='처리할 도서 수 제한 (기본값: None)')
    
    args = parser.parse_args()
    logger = Logger().get()
    
    try:
        start_time = time.time()
        pipeline = BookVectorPipeline()
        
    # 배치 크기에 따른 처리 방식 설명
        if args.batch_size == 1:
            logger.info("도서 벡터화 파이프라인 시작 (단일 처리 모드)")
        else:
            logger.info(f"도서 벡터화 파이프라인 시작 (배치 처리 모드, 배치 크기: {args.batch_size})")
        
        results = pipeline.process_books_in_batches(batch_size=args.batch_size, limit=args.limit)
        
        end_time = time.time()
        
        processing_mode = "단일" if args.batch_size == 1 else "배치"
        print(f"\n=== {processing_mode} 처리 결과 ===")
        print(f"상태: {results['status']}")
        print(f"메시지: {results['message']}")
        print(f"총 도서 수: {results['total_books']}")
        print(f"성공: {results['success_count']}")
        print(f"실패: {results['error_count']}")
        elapsed_time = end_time - start_time
        print(f"코드 실행에 걸린 총 시간: {elapsed_time:.4f}초")
        
        if args.batch_size > 1 and results.get('batch_results'):
            print(f"\n=== 배치별 처리 결과 (배치 크기: {args.batch_size}) ===")
            for batch_result in results['batch_results']:
                print(f"배치 {batch_result['batch_number']}: "
                      f"{batch_result['books_in_batch']}권 중 "
                      f"성공 {batch_result['success_count']}권, "
                      f"실패 {batch_result['error_count']}권")
        
    except Exception as e:
        logger.error(f"메인 실행 중 오류 발생: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()