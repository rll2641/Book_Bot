import re
import ast
from langchain_experimental.plan_and_execute.schema import Step, PlanOutputParser, Plan
from typing import Tuple, Optional, List

class CustomParser(PlanOutputParser):
    @classmethod
    def parse(cls, text: str) -> Plan:
        lines = [line.strip() for line in text.splitlines() if re.match(r'^\d+\.', line)]
        steps = [Step(value=line) for line in lines]
        return Plan(steps=steps)

    @classmethod
    def extract_action_and_input(cls, step_value: str) -> Tuple[str, str]:
        """
        step_value: e.g., "2. ClassifyTaskTool: [SplitQuestionTool 결과 중 질문 1]"
        returns: ("ClassifyTaskTool", "[SplitQuestionTool 결과 중 질문 1]")
        """
        match = re.match(r"^\d+\.\s*(\w+):\s*(.+)$", step_value.strip())
        if not match:
            raise ValueError(f"Invalid step format: {step_value}")
        action, action_input = match.groups()
        return action, action_input
    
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
        """
        마크다운 코드블록 형식(```sql ... ```)에서 SQL 쿼리만 추출
        """
        pattern = r"```sql\s*(.*?)\s*```"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None
    
    @classmethod
    def extract_task_type(cls, text: str) -> Optional[str]:
        match = re.search(r"- 작업 유형:\s*(.+)", text)
        if match:
            return match.group(1).strip()
        return None


