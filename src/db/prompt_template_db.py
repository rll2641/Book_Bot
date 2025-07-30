from src.db.query_processor import execute_query

def find_template_by_name(name: str):
    context = {
            "name": name
        }
    
    result = execute_query(template_name="select_prompt", context=context)

    return result[0]

    