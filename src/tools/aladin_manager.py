import os
import requests
import xml.etree.ElementTree as ET
from typing import Dict, Any, List, Optional

from src.config.logger_config import Logger


class AladinAPIManager:
    """
    알라딘 API 호출하는 클래스

    Attributes:
        ttb_key: 알라딘 API 키
        base_url: 알라딘 API URL
        logger: 로깅 객체
    """
    
    def __init__(self, ttb_key= None):
        """
        초기화 함수

        Args:
            ttb_key(str): 알라딘 API 키
        """

        self.ttb_key = ttb_key or os.getenv('ALADIN_API_KEY')
        self.base_url = "http://www.aladin.co.kr/ttb/api/ItemSearch.aspx"
        self.logger = Logger.get()
        
        if not self.ttb_key:
            raise ValueError("ALADIN_API_KEY가 설정되지 않았습니다.")
        
    def search_books(self, 
                    query: str,
                    query_type: str = "Keyword",
                    search_target: str = "Book", 
                    sort: str = "Accuracy",
                    max_results: int = 10) -> List[Dict[str, Any]]:
        """
        알라딘 API 로 도서 검색하는 함수

        Args:
            query(str): 검색어
            query_type(str): 검색 유형
            search_target(str): 검색 대상
            sort(str): 정렬 기준
            max_results(int): 검색 결과 개수

        Returns:
            List[Dict[str, Any]]: API 응답 파싱 결과
        """
        
        params = {
            'ttbkey': self.ttb_key,
            'Query': query,
            'QueryType': query_type,
            'SearchTarget': search_target,
            'Start': 1,
            'MaxResults': min(max_results, 10),
            'Sort': sort,
            'Cover': 'Big',
            'Output': 'xml',
            'Version': '20131101',
            'InputEncoding': 'utf-8'
        }
        
        try:
            self.logger.info(f"알라딘 API 검색 시작: {query} ({query_type})")
            
            request_url = f"{self.base_url}?" + "&".join([f"{k}={v}" for k, v in params.items()])
            self.logger.info(f"요청 URL: {request_url}")
            
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            
            xml_preview = response.content.decode('utf-8', errors='ignore')[:1000]
            self.logger.debug(f"XML 응답 미리보기 (첫 1000자): {xml_preview}")
            
            return self._parse_xml_response(response.content)
            
        except requests.RequestException as e:
            self.logger.error(f"알라딘 API 요청 실패: {e}")
            return []
        except Exception as e:
            self.logger.error(f"알라딘 API 검색 중 오류: {e}")
            return []
    
    def _parse_xml_response(self, xml_content: bytes) -> List[Dict[str, Any]]:
        """
        XML 파싱 함수

        Args:
            xml(bytes): xml 원본

        Returns:
            List[Dict[str, Any]]: API 응답 파싱 결과
        """

        try:
            self.logger.info("XML 파싱 시작")
            root = ET.fromstring(xml_content)
            
            if root.tag.startswith('{'):
                namespace_uri = root.tag.split('}')[0][1:]
                namespace = {'ns': namespace_uri}
            else:
                self.logger.info("네임스페이스 없음")
                namespace = {}
            
            if namespace:
                error_code = root.find('.//ns:errorCode', namespace)
                total_results = root.find('.//ns:totalResults', namespace)
                items = root.findall('.//ns:item', namespace)
            else:
                error_code = root.find('.//errorCode')
                total_results = root.find('.//totalResults')
                items = root.findall('.//item')
            
            if error_code is not None:
                error_msg = root.find('.//ns:errorMessage', namespace) if namespace else root.find('.//errorMessage')
                self.logger.warning(f"알라딘 API 에러 - 코드: {error_code.text}, 메시지: {error_msg.text if error_msg is not None else 'N/A'}")
                return []
            
            if total_results is not None:
                self.logger.info(f"알라딘 API 전체 결과 수: {total_results.text}")
            else:
                self.logger.warning("totalResults 태그를 찾을 수 없음")
            
            self.logger.info(f"파싱된 아이템 수: {len(items)}")
            
            if items:
                first_item = items[0]
                child_tags = [child.tag for child in first_item]
                self.logger.info(f"첫 번째 아이템의 자식 태그들: {child_tags}")
            
            books = []
            for i, item in enumerate(items):
                book_data = self._extract_book_data(item, namespace)
                if book_data:
                    books.append(book_data)
                    if i == 0:
                        self.logger.info(f"첫 번째 책 데이터: {book_data}")
            
            self.logger.info(f"알라딘 API에서 {len(books)}건 검색 완료")
            return books
            
        except ET.ParseError as e:
            self.logger.error(f"XML 파싱 실패: {e}")
            xml_str = xml_content.decode('utf-8', errors='ignore')[:500]
            self.logger.error(f"XML 내용 (처음 500자): {xml_str}")
            return []
        except Exception as e:
            self.logger.error(f"XML 파싱 중 예상치 못한 오류: {e}")
            return []
    
    def _extract_book_data(self, item, namespace: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """
        책 데이터 추출 함수

        Args:
            item: 책 데이터
            namespace(Dcit[str, str])

        Returns:
            Optional[Dict[str, Any]]: 책 데이터 추출 결과
        """

        def safe_text(element, tag, default=''):
            """
            str 전처리 함수
            """

            if namespace:
                elem = element.find(f'ns:{tag}', namespace)
                if elem is not None:
                    return elem.text or default
            
            elem = element.find(tag)
            if elem is not None:
                return elem.text or default
                
            return default
        
        def safe_int(element, tag, default=0):
            """
            int 전처리 함수
            """

            text = safe_text(element, tag, '0')
            try:
                return int(text) if text and text != '0' else default
            except ValueError:
                return default
        
        try:
            return {
                'isbn': safe_text(item, 'isbn13') or safe_text(item, 'isbn'),
                'title': safe_text(item, 'title'),
                'author': safe_text(item, 'author'),
                'publisher': safe_text(item, 'publisher'),
                'pub_date': safe_text(item, 'pubDate'),
                'price_standard': safe_int(item, 'priceStandard'),
                'price_sales': safe_int(item, 'priceSales'),
                'description': safe_text(item, 'description'),
                'customer_review_rank': safe_text(item, 'customerReviewRank'),
                'category_name': safe_text(item, 'categoryName'),
                'cover_url': safe_text(item, 'cover'),
                'link': safe_text(item, 'link'),
                'sales_point': safe_int(item, 'salesPoint')
            }
            
        except Exception as e:
            self.logger.error(f"도서 데이터 추출 실패: {e}")
            return None