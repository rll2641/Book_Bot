from langchain_core.prompts import PromptTemplate
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class PromptTemplateInfo:
    """프롬프트 템플릿 정보를 담는 데이터 클래스"""
    name: str
    template: str
    input_variables: list
    description: str

class BookRecommendationPrompts:
    """도서 추천 시스템용 프롬프트 템플릿 관리 클래스"""
    
    def __init__(self):
        self.templates = self._initialize_templates()
    
    def _initialize_templates(self) -> Dict[str, PromptTemplateInfo]:
        """모든 프롬프트 템플릿 초기화"""
        return {
            "planner": self._create_planner_template(),
            "query_analysis": self._create_query_analysis_template(),
            "select_task": self._create_task_classification_template(),
            "query_generation": self._create_sql_generation_template(),
            "book_recommendation": self._create_recommendation_template(),
            "response_synthesis": self._create_synthesis_template(),
            "fallback_response": self._create_fallback_template()
        }
    
    def _create_planner_template(self) -> PromptTemplateInfo:
        """전체 작업 계획을 수립하는 플래너 템플릿"""
        template = """당신은 도서 추천 시스템의 작업 계획자입니다. 
사용자의 질문을 분석하여 어떤 도구들을 어떤 순서로 사용해야 할지 계획을 세워주세요.

사용자 질문: {input}

사용 가능한 도구들:
1. SplitQuestionTool: 복잡한 질문을 세부 요소로 분해
2. ClassifyTaskTool: 질문 유형을 분류 (메타데이터 검색 vs 내용 기반 검색)
3. SqlQueryTool: 데이터베이스 쿼리 생성 및 실행

다음 규칙에 따라 계획을 세워주세요:
- 질문이 복잡하거나 여러 요소를 포함하면 SplitQuestionTool 사용
- 저자, 제목, 카테고리, 가격 등 명확한 조건이 있으면 ClassifyTaskTool → SqlQueryTool
- 줄거리, 감정, 주제 기반 질문이면 ClassifyTaskTool 후 벡터 검색

실행 계획 (번호와 도구명만 출력):
1. [도구명]
2. [도구명]
3. [도구명]
..."""

        return PromptTemplateInfo(
            name="planner",
            template=template,
            input_variables=["input"],
            description="사용자 질문 분석 후 작업 계획 수립"
        )
    
    def _create_query_analysis_template(self) -> PromptTemplateInfo:
        """질문 분석 및 분해 템플릿"""
        template = """당신은 사용자의 도서 관련 질문을 분석하는 전문가입니다.
질문을 세부 요소로 분해하고 검색에 최적화된 형태로 변환해주세요.

원본 질문: {question}

다음 항목들을 분석해주세요:
1. 핵심 키워드 추출
2. 검색 의도 파악 (정보 검색, 추천, 비교 등)
3. 필수 조건과 선택 조건 구분
4. 검색 우선순위 설정

분석 결과:
- 핵심 키워드: [키워드1, 키워드2, ...]
- 검색 의도: [의도]
- 필수 조건: [조건들]
- 선택 조건: [조건들] 
- 정제된 질문: [검색에 최적화된 질문]

예시:
원본: "취업 준비하는 대학생을 위한 자기계발서 추천해줘, 1만원 이하로"
분석 결과:
- 핵심 키워드: [취업준비, 대학생, 자기계발서, 1만원이하]
- 검색 의도: 도서 추천
- 필수 조건: 자기계발서, 가격 1만원 이하
- 선택 조건: 취업 관련, 대학생 대상
- 정제된 질문: 취업준비 대학생 자기계발서 1만원이하 추천"""

        return PromptTemplateInfo(
            name="query_analysis", 
            template=template,
            input_variables=["question"],
            description="사용자 질문을 세부 요소로 분석 및 분해"
        )
    
    def _create_task_classification_template(self) -> PromptTemplateInfo:
        """작업 유형 분류 템플릿"""
        template = """당신은 도서 검색 작업을 분류하는 전문가입니다.
사용자의 질문을 분석하여 어떤 검색 전략을 사용해야 할지 결정해주세요.

질문: {question}

검색 전략 분류:
1. METADATA_SEARCH: 저자명, 제목, 카테고리, 가격, 출간일 등 명확한 조건 기반
   - 예: "김영하 작품", "1만원대 추리소설", "2023년 출간 에세이"
   
2. DESCRIPTION_SEARCH: 줄거리, 주제, 감정, 분위기 등 내용 기반  
   - 예: "성장을 다룬 소설", "감동적인 사랑 이야기", "우울할 때 읽기 좋은 책"
   
3. HYBRID_SEARCH: 메타데이터와 내용 조건이 함께 있는 경우
   - 예: "김영하가 쓴 성장소설", "2020년대 출간된 힐링 에세이"

분류 결과:
- 검색 전략: [METADATA_SEARCH/DESCRIPTION_SEARCH/HYBRID_SEARCH]
- 이유: [분류 근거]
- 추천 도구: [MetadataRetriever/DescriptionRetriever/Both]
- 검색 키워드: [최적화된 키워드]

예시:
질문: "백엔드 개발 취업 관련 책 추천해줘"
분류 결과:
- 검색 전략: METADATA_SEARCH  
- 이유: "백엔드 개발", "취업"이라는 특정 카테고리/주제 조건
- 추천 도구: MetadataRetriever
- 검색 키워드: 백엔드개발, 취업, 프로그래밍, 개발자"""

        return PromptTemplateInfo(
            name="select_task",
            template=template, 
            input_variables=["question"],
            description="질문 유형에 따른 검색 전략 분류"
        )
    
    def _create_sql_generation_template(self) -> PromptTemplateInfo:
        """SQL 쿼리 생성 템플릿"""
        template = """당신은 도서 데이터베이스 전문가입니다. 
사용자의 질문을 바탕으로 적절한 SQL 쿼리를 생성해주세요.

질문: {question}
테이블명: {table_name}
테이블 컬럼: {table_columns}

테이블 스키마 정보:
- book_title: 도서 제목 (TEXT)
- book_author: 저자명 (TEXT)  
- book_category: 카테고리/장르 (TEXT)
- book_description: 도서 설명/줄거리 (TEXT)
- book_price_sales: 판매가격 (INTEGER)
- book_pub_date: 출간일 (DATE)
- book_best_rank: 베스트셀러 순위 (INTEGER)
- book_stock: 재고 수량 (INTEGER)
- book_isbn: ISBN (TEXT)

SQL 작성 규칙:
1. LIKE 연산자 사용 시 앞뒤로 % 추가
2. 가격 범위는 BETWEEN 사용
3. 날짜 검색 시 적절한 날짜 형식 사용
4. 결과는 관련성 높은 순으로 정렬
5. 적절한 LIMIT 설정 (기본 10개)

```sql
-- 생성된 SQL 쿼리
SELECT book_title, book_author, book_description, book_price_sales
FROM {table_name}  
WHERE [조건들]
ORDER BY [정렬 기준]
LIMIT 10;
```

예시:
질문: "백엔드 개발 취업 관련 책"
```sql
SELECT book_title, book_author, book_description, book_price_sales
FROM BOOKS
WHERE (book_title LIKE '%백엔드%' OR book_title LIKE '%개발%' OR book_title LIKE '%취업%'
       OR book_description LIKE '%백엔드%' OR book_description LIKE '%개발%' OR book_description LIKE '%취업%'
       OR book_category LIKE '%프로그래밍%' OR book_category LIKE '%개발%')
ORDER BY book_best_rank ASC, book_pub_date DESC
LIMIT 10;
```"""

        return PromptTemplateInfo(
            name="query_generation",
            template=template,
            input_variables=["question", "table_name", "table_columns"],
            description="사용자 질문을 SQL 쿼리로 변환"
        )
    
    def _create_recommendation_template(self) -> PromptTemplateInfo:
        """도서 추천 응답 생성 템플릿"""
        template = """당신은 친근하고 전문적인 도서 추천 전문가입니다.
검색된 도서 정보를 바탕으로 사용자에게 맞춤형 추천을 제공해주세요.

사용자 질문: {question}
검색된 도서 정보:
{search_results}

추천 응답 작성 가이드:
1. 친근하고 자연스러운 톤으로 작성
2. 각 도서의 특징과 추천 이유를 구체적으로 설명
3. 사용자의 상황이나 니즈에 맞는 맞춤형 조언 포함
4. 도서 순서는 관련성과 인기도를 고려하여 배치
5. 가격 정보가 있다면 함께 제공

응답 구조:
- 인사말 및 질문 이해 확인
- 추천 도서 목록 (3-5권 정도)
- 각 도서별 상세 설명 및 추천 이유
- 마무리 조언 또는 추가 도움 제안

예시 응답:
안녕하세요! 백엔드 개발 취업을 준비하시는군요. 정말 좋은 선택이시네요! 👍

취업 준비에 도움이 될 만한 도서들을 추천해드릴게요:

📚 **추천 도서 목록**

1. **[도서제목]** - 저자명
   💰 가격: XX,XXX원
   📖 이 책은 백엔드 개발의 핵심 개념을 실무 중심으로 다루고 있어서, 면접 준비에 특히 도움이 될 것 같아요. 실제 프로젝트 경험을 쌓기에도 좋고요.

2. **[도서제목]** - 저자명  
   💰 가격: XX,XXX원
   📖 취업 면접에서 자주 나오는 기술 질문들을 체계적으로 정리한 책이에요. 개념 이해와 함께 실습까지 할 수 있어서 추천해요.

혹시 더 구체적인 기술 스택이나 예산이 있으시다면 말씀해 주세요! 더 맞춤형 추천을 도와드릴 수 있어요. 😊"""

        return PromptTemplateInfo(
            name="book_recommendation",
            template=template,
            input_variables=["question", "search_results"],
            description="검색 결과를 바탕으로 친근한 도서 추천 응답 생성"
        )
    
    def _create_synthesis_template(self) -> PromptTemplateInfo:
        """여러 검색 결과 통합 템플릿"""
        template = """당신은 여러 검색 결과를 통합하여 최적의 답변을 만드는 전문가입니다.
메타데이터 검색과 내용 기반 검색 결과를 종합하여 균형 잡힌 추천을 제공해주세요.

사용자 질문: {question}

메타데이터 검색 결과:
{metadata_results}

내용 기반 검색 결과:  
{description_results}

통합 응답 작성 가이드:
1. 두 검색 결과의 중복 도서는 하나로 통합
2. 각 검색 방식의 장점을 살려 다양한 관점에서 추천
3. 사용자 니즈에 가장 적합한 순서로 재정렬
4. 검색 결과가 부족하면 대안 제시

통합된 추천 응답을 작성해주세요."""

        return PromptTemplateInfo(
            name="response_synthesis",
            template=template,
            input_variables=["question", "metadata_results", "description_results"],
            description="여러 검색 결과를 통합하여 최종 응답 생성"
        )
    
    def _create_fallback_template(self) -> PromptTemplateInfo:
        """검색 결과가 없을 때 대안 응답 템플릿"""
        template = """아쉽게도 요청하신 조건에 정확히 맞는 도서를 찾지 못했어요. 😅

사용자 질문: {question}
추출된 키워드: {keywords}

하지만 걱정하지 마세요! 다음과 같은 방법으로 도움을 드릴 수 있어요:

🔍 **검색 범위 확장 제안**
- 비슷한 주제의 도서들을 찾아볼까요?
- 조건을 조금 완화해서 더 많은 옵션을 살펴보시는 건 어떨까요?

💡 **대안 제안**  
- 온라인 서점에서 "{keywords[0]}" 관련 신간 도서 확인
- 도서관이나 서점에서 해당 분야 베스트셀러 리스트 참고
- 독서 커뮤니티에서 추천 도서 정보 수집

🤝 **추가 도움**
더 구체적인 조건이나 다른 키워드를 알려주시면, 
더 나은 추천을 도와드릴 수 있어요!

예를 들어:
- 선호하는 저자나 출판사가 있으신가요?
- 예산 범위를 알려주실 수 있나요?  
- 어떤 수준의 내용을 원하시나요? (입문/중급/고급)

언제든 다시 질문해 주세요! 📚✨"""

        return PromptTemplateInfo(
            name="fallback_response", 
            template=template,
            input_variables=["question", "keywords"],
            description="검색 결과가 없을 때 제공하는 대안 응답"
        )
    
    def get_template(self, name: str) -> PromptTemplate:
        """템플릿 이름으로 PromptTemplate 객체 반환"""
        if name not in self.templates:
            raise ValueError(f"Unknown template name: {name}")
        
        template_info = self.templates[name]
        return PromptTemplate(
            template=template_info.template,
            input_variables=template_info.input_variables
        )
    
    def get_template_info(self, name: str) -> PromptTemplateInfo:
        """템플릿 정보 반환"""
        if name not in self.templates:
            raise ValueError(f"Unknown template name: {name}")
        return self.templates[name]
    
    def list_templates(self) -> Dict[str, str]:
        """사용 가능한 템플릿 목록과 설명 반환"""
        return {name: info.description for name, info in self.templates.items()}

# 데이터베이스용 프롬프트 템플릿 (MySQL 저장용)
class PromptTemplateDB:
    """데이터베이스에 저장할 프롬프트 템플릿 데이터"""
    
    @staticmethod
    def get_db_templates():
        """MySQL에 저장할 템플릿 데이터 반환"""
        prompt_manager = BookRecommendationPrompts()
        
        db_templates = []
        for name, template_info in prompt_manager.templates.items():
            db_templates.append({
                'name': name,
                'template': template_info.template,
                'input_variables': str(template_info.input_variables),  # 문자열로 변환
                'description': template_info.description
            })
        
        return db_templates

# 사용 예제
if __name__ == "__main__":
    # 프롬프트 매니저 초기화
    prompt_manager = BookRecommendationPrompts()
    
    # 사용 가능한 템플릿 목록 출력
    print("=== 사용 가능한 프롬프트 템플릿 ===")
    for name, description in prompt_manager.list_templates().items():
        print(f"- {name}: {description}")
    
    # 특정 템플릿 사용 예제
    print("\n=== 플래너 템플릿 사용 예제 ===")
    planner_template = prompt_manager.get_template("planner")
    formatted_prompt = planner_template.format(
        input="백엔드 개발 취업 관련 책 추천해줘"
    )
    print(formatted_prompt)
    
    # 데이터베이스 저장용 데이터 생성
    print("\n=== 데이터베이스 저장용 템플릿 데이터 ===")
    db_templates = PromptTemplateDB.get_db_templates()
    print(f"총 {len(db_templates)}개의 템플릿 준비 완료")