from pathlib import Path
from jinja2 import Environment, FileSystemLoader

from src.db.rdb.db_pool import DBPool


BASE_DIR = Path(__file__).resolve().parent.parent.parent
TEMPLATE_DIR = BASE_DIR / "sql"

def render_sql_and_params(template_name: str, context: dict) -> tuple[str, list]:
    """
    SQL 파일, parameter DB 객체에서 실행할 수 있도록 전처리하는 함수

    Args:
        template_name(str): SQL 파일 이름
        context(dict): 삽입할 parameter

    Returns:
        tuple[str, list]: 렌더링한 SQL 파일, parameter 리스트
    """
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),  
        extensions=["jinja2.ext.do"]        
    )
    
    template = env.get_template(f"{template_name}.sql")

    runtime_context = context.copy()
    runtime_context["params"] = []

    rendered_sql = template.render(**runtime_context)
    return rendered_sql, runtime_context["params"]


def execute_query(template_name: str, context: dict):
    """
    쿼리 실행 함수

    Args:
        template_name(str): SQL 파일 이름
        context(dict): 삽입할 parameter

    Returns:
        object: 쿼리 실행 결과
    """

    sql, params = render_sql_and_params(template_name, context)

    db = DBPool()
    conn = db.get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(sql, params)
    results = cursor.fetchall()

    cursor.close()
    conn.close()
    return results