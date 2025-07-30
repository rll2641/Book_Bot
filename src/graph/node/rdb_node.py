from typing import cast
import json

from graph.state.graph_state import GraphState
from util.custom_parser import CustomParser


class RdbNode:
    
    def __init__(self, tools):
        self.tools = tools
        
    async def keyword_mapping_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question = state["original_input"]

        res = self.tools["KeywordMappingTool"].invoke({
                                    "question": question
                                    })
        
        print(res.text())

        table_columns = CustomParser.parse_json_code_block(code_block=res.text())

        new_state = {
            **state,
            "question_idx": idx + 1,
            "original_input": table_columns["normalized_question"],
            "table_columns": table_columns["mapped_columns"],
            "results_log": state["results_log"] + [f"{idx}: 질의정제 완료"]
        }
    
        # print(f"\n[KEYWORD] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)

    async def nl2sql_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question = state["original_input"]
        table_columns = state["table_columns"]
        res = self.tools["SqlGenerateTool"].invoke({
                                    "question": question,
                                    "table_columns": table_columns
                                    })
        print("==================SQL===================", res.text())

        sql = CustomParser.extract_sql_from_markdown(res.text())

        if sql:
            new_state = {
                **state,
                "question_idx": idx + 1,
                "sql_queries": sql,
                "results_log": state["results_log"] + [f"{idx}: NL2SQL 완료"]
            }
        else:
            new_state = {
                **state,
                "question_idx": idx + 1,
                "results_log": state["results_log"] + [f"{idx}: NL2SQL 실패"]
            }

        # print(f"\n[NL2SQL] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)
        
    async def execute_query_node(self, state: GraphState) -> GraphState:
        print("EXECUTE")
        idx = state["question_idx"]
        sql = state["sql_queries"]
        if sql is None:
            raise Exception("NONENONENONENONENONENONENONE")
        res = self.tools["RunSqlTool"](sql)
        print("EXEC", sql, res)

        new_state = {
            **state,
            "question_idx": idx + 1,
            "query_results": res,
            "results_log": state["results_log"] + [f"{idx}: RDB 조회 완료"],
            "has_books": True
        }
        # try:
        #     print(f"\n[RUN QUERY] {json.dumps(new_state, indent=2, ensure_ascii=False)}")
        # except Exception:
        #     print(f"\n[RUN QUERY] {new_state}")

        return cast(GraphState, new_state)
    
