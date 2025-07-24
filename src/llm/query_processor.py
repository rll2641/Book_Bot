"""
LLM 기반 쿼리 전처리기

이 모듈은 사용자의 자연어 쿼리를 분석하여 검색에 최적화된 형태로 변환합니다.
초보자도 쉽게 이해할 수 있도록 단순하게 구현되었습니다.

작성자: Manus AI
작성일: 2025년 7월 23일
"""

import openai
import json
import os
import time
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

load_dotenv()

class LLMQueryProcessor:
    """
    LLM을 사용하여 사용자 쿼리를 분석하고 개선하는 클래스
    
    주요 기능:
    1. 메타데이터 쿼리 분석 (저자, 제목, 카테고리 등 추출)
    2. 줄거리 쿼리 분석 (주제, 감정, 장르 등 추출)
    3. 자연어 쿼리를 검색 친화적 형태로 변환
    """
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        """
        LLM 쿼리 프로세서 초기화
        
        Args:
            model: 사용할 OpenAI 모델명 (기본값: gpt-3.5-turbo)
        """
        self.model = model
        self.client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        )
    
    def process_metadata_query(self, query: str) -> Dict[str, Any]:
        """
        메타데이터 검색을 위한 쿼리 분석
        
        사용자 쿼리에서 저자명, 제목, 카테고리, 가격 등의 정보를 추출합니다.
        
        Args:
            query: 사용자 입력 쿼리
            
        Returns:
            분석 결과 딕셔너리:
            - processed_query: 정제된 쿼리
            - author: 추출된 저자명
            - title: 추출된 제목
            - category: 추출된 카테고리
            - price_range: 추출된 가격 범위
        """
        prompt = f"""
                    다음 사용자 쿼리에서 도서 메타데이터 정보를 추출해주세요:
                    해당 되는 내용이 없다면 null을 삽입해주세요.

                    쿼리: "{query}"

                    다음 JSON 형식으로 응답해주세요:
                    {{
                        "processed_query": "정제된 검색어",
                        "book_title": "도서 제목", 
                        "book_author": "저자명",
                        "book_category": "카테고리/장르",
                        "book_stock" : "도서 재고",
                        "book_pub_date" : "도서 발행일",
                        "book_best_rank" : "베스트셀러 순위",
                        "price": "가격",
                        "price_range" : "가격 범위
                    }}

                    예시:
                    - "김영하 소설" → author: "김영하", category: "소설"
                    - "1만원대 추리소설" → category: "추리소설", price_range: "10000-19999"
                """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            print(f"LLM 처리 오류: {e}")
            # 오류 시 기본값 반환
            return {
                "processed_query": query,
                "author": None,
                "title": None,
                "category": None,
                "price_range": None
            }
    
    def process_description_query(self, query: str) -> Dict[str, Any]:
        """
        줄거리 검색을 위한 쿼리 분석
        
        사용자 쿼리에서 주제, 감정, 장르 등의 의미적 정보를 추출합니다.
        
        Args:
            query: 사용자 입력 쿼리
            
        Returns:
            분석 결과 딕셔너리:
            - processed_query: 정제된 쿼리
            - themes: 추출된 주제들
            - emotions: 추출된 감정들
            - genres: 추출된 장르들
        """
        prompt = f"""
                    다음 사용자 쿼리에서 줄거리/내용 관련 정보를 추출해주세요. 만약 해당되는 것이 없다면 null값 기입:

                    쿼리: "{query}"

                    다음 JSON 형식으로 응답해주세요:
                    {{
                        "processed_query": "정제된 검색어",
                        "themes": ["주제1", "주제2"],
                        "emotions": ["감정1", "감정2"], 
                        "genres": ["장르1", "장르2"]
                    }}

                    예시:
                    - "성장과 자아발견을 다룬 소설" → themes: ["성장", "자아발견"], genres: ["성장소설"]
                    - "슬프지만 아름다운 사랑 이야기" → themes: ["사랑"], emotions: ["슬픔", "아름다움"], genres: ["로맨스"]
                """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            print(f"LLM 처리 오류: {e}")
            # 오류 시 기본값 반환
            return {
                "processed_query": query,
                "themes": [],
                "emotions": [],
                "genres": []
            }
    
    def enhance_query(self, query: str, search_type: str = "general") -> str:
        """
        쿼리를 검색에 더 적합한 형태로 개선
        
        Args:
            query: 원본 쿼리
            search_type: 검색 타입 ("metadata" 또는 "plot")
            
        Returns:
            개선된 쿼리 문자열
        """
        if search_type == "metadata":
            result = self.process_metadata_query(query)
            return result["processed_query"]
        elif search_type == "plot":
            result = self.process_plot_query(query)
            return result["processed_query"]
        else:
            return query


# 사용 예제
if __name__ == "__main__":
    
    start_time = time.time()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY 환경변수를 설정해주세요.")
        exit(1)
    
    processor = LLMQueryProcessor()
    
    # 메타데이터 쿼리 테스트
    print("=== 메타데이터 쿼리 분석 ===")
    metadata_query = "조지훈의 추리 작품"
    result = processor.process_metadata_query(metadata_query)
    print(f"입력: {metadata_query}")
    print(f"결과: {json.dumps(result, ensure_ascii=False, indent=2)}")
    
    # 줄거리 쿼리 테스트 
    print("\n=== 줄거리 쿼리 분석 ===")
    plot_query = "성장과 자아발견을 다룬 감동적인 이야기"
    result = processor.process_description_query(plot_query)
    print(f"입력: {plot_query}")
    print(f"결과: {json.dumps(result, ensure_ascii=False, indent=2)}")

    end_time = time.time()

    print(f"{round((end_time - start_time),2)}초")