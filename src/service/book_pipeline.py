import traceback
import time
import argparse
from typing import Dict, Any, List

from src.config.logger_config import Logger
from src.db.rdb.db_pool import DBPool
from src.db.vector_db.chroma_manager import ChromaDBManager
from src.db.vector_db.vector_store import VectorStore
from src.model.book_models import BookResult
from src.model.response_model import ApiResponse, ResponseStatus


class BookVectorPipeline:
    """
    MySQL 데이터 -> ChroamaDB 데이터 이관용 함수 정의 클래스
    """
    
    def __init__(self):
        self.db_pool = DBPool()
        self.chroma_manager = ChromaDBManager()
        self.vector_store = VectorStore(self.chroma_manager)
        self.logger = Logger.get()
        
    def fetch_books_from_mysql(self, limit: int = None) -> List[Dict[str, Any]]:
        """
        Mysql에서 도서 정보 가져오기

        Args:
            limit(int): 조회할 데이터 개수

        Returns:
            List[Dict[str, Any]]: 조회한 도서 목록
        """
        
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
    
    def process_single_book(self, book_data: Dict[str, Any]) -> ApiResponse[BookResult]:
        """
        단일 도서에 대한 데이터 이관

        Args:
            book_data(Dict[str, Any]): 책 정보
        
        Returns:
            ApiResponse[BookResult]: Vector DB 저장 결과
        """

        try:
            self.logger.info(f"도서 처리 시작: {book_data.get('book_title', 'Unknown')}")
            result = self.vector_store.save_store_book(book_data)

            if result.status == ResponseStatus.SUCCESS:
                self.logger.info(f"도서 처리 완료: {book_data.get('book_title', 'Unknown')}")
            else:
                self.logger.error(f"도서 처리 실패: {result.message}")

            return result

        except Exception as e:
            self.logger.error(f"도서 처리 중 오류 발생: {str(e)}")
            return ApiResponse.error(message=str(e))

    def process_books_in_batches(self, batch_size: int = 1000, limit: int = None) -> ApiResponse[BookResult]:
        """
        모든 도서에 대한 데이터 이관

        Args:
            batch_size(int): Batch 로 처리할 크기
            limit(int): RDB 에서 조회할 데이터 개수

        Returns:
            ApiResponse[BookResult]: Vector DB 저장 결과
        """

        try:
            books = self.fetch_books_from_mysql(limit)
            if not books:
                return ApiResponse.error(message="처리할 도서가 없습니다.")

            self.logger.info(f"배치 처리 시작: 총 {len(books)}권, 배치 크기 : {batch_size}")
            results = self.vector_store.save_store_books(books, batch_size)

            self.logger.info(f"배치 처리 완료: {results.message}")
            return results

        except Exception as e:
            self.logger.error(f"배치 처리 중 오류 발생: {str(e)}")
            return ApiResponse.error(message=str(e))


def main():
    """
    MySQL 데이터 -> ChroamaDB 데이터 이관 파이프라인
    """

    parser = argparse.ArgumentParser(description='도서 벡터화 파이프라인')
    parser.add_argument('--batch-size', type=int, default=1, help='배치 처리 크기 (기본값:1, 단일 처리)')
    parser.add_argument('--limit', type=int, default=None, help='처리할 도서 수 제한 (기본값: None)')
    parser.add_argument('--show-details', action='store_true', help='상세 결과 표시 (실패한 도서 목록 등)')
    args = parser.parse_args()
    logger = Logger().get()

    try:
        pipeline = BookVectorPipeline()

        processing_mode = "단일" if args.batch_size == 1 else "배치"
        logger.info(f"도서 벡터화 파이프라인 시작 ({processing_mode} 처리 모드, 배치 크기: {args.batch_size})")

        start_time = time.time()
        results = pipeline.process_books_in_batches(batch_size=args.batch_size, limit=args.limit)

        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"\n=== {processing_mode} 처리 결과 ===")
        print(f"상태: {results.status.value}")
        print(f"메시지: {results.message}")
        print(f"처리 시간: {elapsed_time:.4f}초")

        if results.content:
            content = results.content
            print(f"총 도서 수: {content.total_books}")
            print(f"성공: {content.success_count}")
            print(f"실패: {content.error_count}")
            print(f"총 청크 수: {content.total_chunks_saved}")

            if content.total_books > 0:
                success_rate = (content.success_count / content.total_books) * 100
                print(f"성공률: {success_rate:.2f}%")

            if args.show_details:
                if content.success_count > 0 and content.total_chunks_saved > 0:
                    avg_chunks = content.total_chunks_saved / content.success_count
                    print(f"\n=== 상세 처리 결과 ===")
                    print(f"성공한 도서들의 총 청크 수: {content.total_chunks_saved}")
                    print(f"도서당 평균 청크 수: {avg_chunks:.2f}")

                if content.failed_books:
                    print(f"\n실패한 도서 목록 ({content.error_count}권):")
                    for i, failed_book in enumerate(content.failed_books[:10], 1):
                        print(f"  {i}. {failed_book.get('title')} (ISBN: {failed_book.get('isbn')})")
                        print(f"     오류: {failed_book.get('error')}")

                    if len(content.failed_books) > 10:
                        print(f"  ... 외 {len(content.failed_books) - 10}권")

    except Exception as e:
        logger.error(f"메인 실행 중 오류 발생: {str(e)}")
        traceback.print_exc()


if __name__ == "__main__":
    main()

