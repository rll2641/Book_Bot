from src.db.rdb.query_processor import execute_query

def find_template_by_name(name: str):
    """
    프롬프트 템플릿 이름 받아서 prompt_template 테이블에서 조회하는 함수

    Args:
        name(str): 프롬프트 템플릿 이름

    Returns:
        object: 테이블 조회 결과
    """

    context = {
            "name": name
        }
    
    result = execute_query(template_name="select_prompt", context=context)

    return result[0]

    