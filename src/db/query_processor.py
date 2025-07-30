from src.db.db_pool import DBPool

from pathlib import Path
from jinja2 import Environment, FileSystemLoader

BASE_DIR = Path(__file__).resolve().parent.parent 
TEMPLATE_DIR = BASE_DIR / "sql"


def render_sql_and_params(template_name: str, context: dict) -> tuple[str, list]:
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
    sql, params = render_sql_and_params(template_name, context)

    db = DBPool()
    conn = db.get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(sql, params)
    results = cursor.fetchall()

    cursor.close()
    conn.close()
    return results