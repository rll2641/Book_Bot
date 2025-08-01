import re
import json
from langchain_experimental.plan_and_execute.schema import Step, PlanOutputParser, Plan
from typing import Optional, List

class CustomParser(PlanOutputParser):
    @classmethod
    def extract_split_question(cls, text: str) -> List[str]:
        """
        '분리된 질문:' 이후에 나오는 번호 매겨진 질문들만 리스트로 추출합니다.
        예: 1. ~~, 2. ~~ 형태의 질문들
        """
        # '분리된 질문:' 이후 텍스트 추출
        split_marker = "분리된 질문:"
        if split_marker not in text:
            return []

        post_text = text.split(split_marker, 1)[1]

        # 번호 형식으로 시작하는 질문들 추출: "1. 질문내용", "2. 질문내용", ...
        pattern = r'^\s*(\d+)\.\s+(.*)'
        lines = post_text.strip().splitlines()

        questions = []
        for line in lines:
            match = re.match(pattern, line)
            if match:
                questions.append(match.group(2).strip())

        return questions

    @classmethod
    def extract_columns(cls, text: str) -> List[str]:
        match = re.search(r"- 매핑된 컬럼:\s*\[(.*?)\]", text)
        if match:
            items = match.group(1).split(",")
            return [item.strip() for item in items]
        else:
            return []
    
    @classmethod
    def extract_sql_from_markdown(cls, text: str) -> Optional[str]:
        # 정규식으로 SELECT부터 ;까지 캡처 (비대소문자 구분)
        match = re.search(r"(SELECT\b.*?;)", text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        else:
            return None
    
    @classmethod
    def extract_task_type(cls, text: str) -> Optional[str]:
        match = re.search(r"- 작업 유형:\s*(.+)", text)
        if match:
            return match.group(1).strip()
        return None
    
    @classmethod
    def parse_json_code_block(cls, code_block: str) -> dict:
        """
        주어진 '''json\n{...}\n''' 형태의 문자열을 파싱하여 dict로 반환합니다.
        """
        # ```json 태그 제거
        clean = re.sub(r"^```json\n|```$", "", code_block.strip(), flags=re.MULTILINE)

        # 여러 JSON 객체가 포함되어 있을 경우 첫 번째 {} 블록만 파싱
        try:
            # 중괄호로 시작하고 끝나는 가장 작은 JSON 객체만 추출
            json_match = re.search(r"\{.*?\}", clean, flags=re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            raise ValueError("JSON 객체를 찾을 수 없습니다.")
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 파싱 실패: {e}")
        
    @classmethod
    def extract_followup_response(cls, text: str) -> str:
        """
        '재질문 응답:'이라는 키워드 이후의 내용을 추출합니다.
        """
        marker = "재질문 응답:"
        idx = text.find(marker)
        if idx == -1:
            raise ValueError("해당 문자열에 '재질문 응답:'이 포함되어 있지 않습니다.")
        return text[idx + len(marker):].strip()
    
    @classmethod
    def extract_and_join_all_content_fields(cls, text: str) -> str:
        """
        텍스트 내에 있는 AIMessage(content='...') 또는 content="..." 형태의 모든 content 값을 추출하고,
        두 줄 개행(\n\n)으로 연결된 하나의 문자열로 반환합니다.
        """
        matches = re.findall(r"content\s*=\s*(['\"])(.*?)\1", text, re.DOTALL)
        contents = [match[1] for match in matches]
        return "\n\n".join(contents)

