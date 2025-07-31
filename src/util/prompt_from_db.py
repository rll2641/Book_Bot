from langchain.prompts import PromptTemplate
import json

from src.db.rdb.prompt_template.prompt_template_db import find_template_by_name


def create_prompt(template_name):
    template_data = find_template_by_name(template_name)
    input_vars = json.loads(template_data["input_variables"])
    template_text = template_data["template"]

    prompt_template = PromptTemplate(
        input_variables=input_vars,
        template=template_text
    )
    
    return prompt_template

