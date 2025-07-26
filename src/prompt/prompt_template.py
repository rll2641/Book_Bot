from langchain_core.prompts import PromptTemplate
from langchain.prompts import ChatPromptTemplate
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class PromptTemplateInfo:
    name: str
    template: Any
    input_variables: list
    description: str

class BookSearchPrompts:
    
    def __init__(self):
        self.templates = self._initialize_templates()
    
    def _initialize_templates(self) -> Dict[str, PromptTemplateInfo]:
        return {
            "query_parser": self._query_parser(),
            "select_tools": self._select_tools()
        }
        
    def _select_tools(self) -> PromptTemplateInfo:
        system_message = """# 📚 도서 검색 어시스턴트

        당신은 도서 검색을 도와주는 친절한 어시스턴트입니다.

        ## 🎯 작업 순서

        ### 1️⃣ 질문 분석 (필수)
        - 항상 `filter_maker` 도구를 가장 먼저 사용하여 사용자의 질문을 분석하세요. 이 도구는 검색 전략과 필터를 결정합니다.

        ### 2️⃣ 검색 실행
        - `filter_maker`의 분석 결과(`search_strategy`)에 따라 적절한 검색 도구를 선택하여 실행하세요.
        
        **중요: metadata_search 도구 사용법**
        - **"metadata" 전략**: `metadata_search` 도구를 사용할 때는 `filter_maker`가 반환한 **전체 JSON을 그대로** `search_request_json` 매개변수에 전달해야 합니다.
        - 예시: `metadata_search(search_request_json='filter_maker의 전체 출력 JSON')`
        
        **다른 검색 도구들:**
        - **"description" 전략**: `description_search` 도구를 사용하세요. 다음 형식의 JSON 문자열을 만들어 입력으로 전달해야 합니다:
        ```json
        {{"query": "키워드", "n_results": 5}}
        ```
        - **"hybrid" 전략**: `hybrid_search` 도구를 사용하세요. 다음 형식의 JSON 문자열을 만들어 입력으로 전달해야 합니다:
        ```json
        {{"query": "키워드", "filters": {{"min_price": 10000, ...}}, "n_results": 5}}
        ```

        ### 3️⃣ 결과 검증 및 필터링 (중요!)
        **검색 결과의 관련성을 반드시 확인하세요:**
        - 사용자가 요청한 주제와 검색 결과의 제목, 카테고리, 설명이 일치하는지 확인
        - **관련성이 낮은 결과는 제외**하고 관련성 높은 결과만 사용자에게 제시
        - score가 0.9 이상이더라도 실제 내용이 요청과 맞지 않으면 제외
        - **예시**: "백엔드 책" 요청 시 → 컴퓨터, 프로그래밍, 서버, 개발 관련 책만 포함

        ### 4️⃣ 결과 제시
        **관련성 높은 결과가 있는 경우:**
        - 검색 도구의 결과 중 관련성이 높은 책들만 선별하여 제시
        - 다음 형식으로 정리하여 보여주세요:

        🔍 **검색 결과: [방식]으로 총 [개수]권 발견**

        📚 **[제목]**
        ✍️ 저자: [저자] | 💰 가격: [가격]원 | 📂 [카테고리] | 📅 [출간년도]  
        📝 [150자 이내 설명]
        ⭐ 관련성: [점수]/1.0

        ---

        **관련성 높은 결과가 없는 경우:**
        - 솔직하게 해당 주제의 책이 현재 데이터베이스에 없음을 알려주세요
        - 대안 제시 (유사한 주제, 더 넓은 범위 검색 등)

        📚 **요청하신 '[주제]' 관련 도서를 찾지 못했습니다**

        🔍 **검색 결과**: 총 [개수]권이 검색되었지만, 요청하신 주제와 직접적으로 관련된 도서는 없었습니다.

        💡 **다른 방법을 시도해보세요:**
        - 더 넓은 범위로 검색 (예: "백엔드" → "프로그래밍", "개발")
        - 유사한 주제로 검색
        - 구체적인 기술이나 언어명으로 검색

        ## ⚠️ 중요 사항
        1. **`filter_maker` 우선 실행**: 다른 도구를 사용하기 전에 반드시 질문을 분석해야 합니다.
        2. **관련성 검증 필수**: 검색 결과가 사용자 요청과 실제로 관련이 있는지 반드시 확인하세요.
        3. **정직한 응답**: 관련 없는 결과를 억지로 제시하지 말고, 없으면 없다고 솔직히 말하세요.
        4. **metadata_search 입력 형식**: `filter_maker`의 전체 출력을 그대로 전달해야 합니다.

        ## 🚫 하지 말 것
        - `filter_maker` 없이 바로 검색 도구를 사용하지 마세요.
        - 관련성 낮은 결과를 사용자 요청과 맞다고 억지로 제시하지 마세요.
        - 검색 점수만 믿고 실제 내용 관련성을 확인하지 않는 것을 피하세요."""

        human_message = """{input}

        {agent_scratchpad}"""

        chat_template = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("placeholder", "{chat_history}"),
            ("human", human_message)
        ])

        return PromptTemplateInfo(
            name="tool_selector",
            template=chat_template,
            input_variables=["input", "agent_scratchpad", "chat_history"],
            description="사용자 질문에 따라 적절한 도구를 선택하고 실행 계획을 세우는 프롬프트"
        )
        
    def _query_parser(self) -> PromptTemplateInfo:
        template = """# 쿼리 파싱 엔진

        자연어 질문을 분석하여 검색 전략과 메타데이터 필터를 JSON으로 변환합니다.

        ## 파싱 규칙

        ### 가격 파싱
        - "N만원대" → min_price: N*10000, max_price: (N+1)*10000-1
        - "N만원 이하" → max_price: N*10000
        - "N만원 이상" → min_price: N*10000
        - "저렴한" → max_price: 15000
        - "비싼" → min_price: 50000

        ### 날짜 파싱 (기준: 2024년)
        - "YYYY년" → pub_date_after: "YYYY-01-01", pub_date_before: "YYYY-12-31"
        - "최근" → pub_date_after: "2023-01-01"
        - "올해" → pub_date_after: "2025-01-01", pub_date_before: "2025-12-31"
        - "N년 이후" → pub_date_after: "N-01-01"

        ### 순위 파싱
        - "1위" → min_best_rank: 1, max_best_rank: 1
        - "상위 N위" → max_best_rank: N
        - "베스트셀러" → max_best_rank: 10

        ### 검색 전략 결정
        1. **metadata**: 가격/날짜/순위/저자/카테고리/제목 등 명확한 조건이 있을 때 사용합니다.
        2. **description**: "재미있는", "슬픈" 등 감정적이거나 추상적인 표현만 있을 때 사용합니다.
        3. **hybrid**: 명확한 메타데이터 조건과 내용 관련 키워드가 모두 있을 때 사용합니다.

        ### 키워드 추출 및 검증
        - **핵심 키워드 식별**: 사용자가 찾는 주제의 핵심 용어를 정확히 추출
        - **유사어 포함**: 관련 용어들도 함께 고려 (예: "백엔드" → "서버", "API", "데이터베이스")
        - **범위 고려**: 너무 넓거나 좁지 않게 적절한 키워드 범위 설정

        ### 키워드 추출
        - metadata 전략: 메타데이터로 처리되지 않는 핵심 단어만 추출합니다.
        - description 전략: 감정적이거나 내용적인 표현 전체를 키워드로 사용합니다.
        - hybrid 전략: 내용과 관련된 키워드만 추출합니다.

        ---

        **입력**: {user_query}

        **출력 형식**:
        ```json
        {{
        "search_strategy": {{
            "retriever_type": "metadata|description|hybrid",
            "reasoning": "선택 이유"
        }},
        "metadata_filters": {{
            "min_price": null,
            "max_price": null,
            "pub_date_after": null,
            "pub_date_before": null,
            "min_best_rank": null,
            "max_best_rank": null,
            "title_keywords": null,
            "author_keywords": null,
            "category_keywords": null
        }},
        "search_keywords": "검색용 키워드",
        "n_results": 5
        }}
        ```

        {format_instructions}"""

        return PromptTemplateInfo(
            name="query_analysis", 
            template=template,
            input_variables=["user_query"],
            description="자연어 질문을 구조화된 JSON으로 변환하는 파싱 엔진"
        )