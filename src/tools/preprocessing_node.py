from typing import cast
from schema.graph_state import GraphState
from agent.custom_parser import CustomParser
import json

class PreprocessingNode:
    
    def __init__(self, tools):
        self.tools = tools
    
    def split_question_node(self, state: GraphState) -> GraphState:
            res = self.tools["SplitQuestionTool"].invoke(state["original_input"])
            split_questions = [q.split(". ", 1)[1] for q in res["text"].split("\n")]

            new_state = {
                **state,
                "split_questions": split_questions,
                "current_question_idx": 0
            }

            print(f"\n[SPLIT] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

            return cast(GraphState, new_state)

    def classify_task_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question_idx = state["current_question_idx"]
        question = state["split_questions"][question_idx]
        res = self.tools["ClassifyTaskTool"].invoke(question)
        print(res["text"])

        task_type = CustomParser.extract_task_type(text=res["text"])

        if task_type == "의도 파악 불가":
            new_state = {
                **state,
                "question_idx": idx + 1,
                "results": state["results"] + [f"{idx}: 의도 파악 불가"]
            }
        else:
            new_state = {
                **state,
                "question_idx": idx + 1,
                "task_types": state["task_types"] + [task_type],
                "results": state["results"] + [f"{idx}: {task_type} 완료"]
            }
        
        print(f"\n[TASK] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)
        
    def keyword_mapping_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question_idx = state["current_question_idx"]
        question = state["split_questions"][question_idx]
        vector_result = state["vector_result"][question_idx]

        res = self.tools["KeywordMappingTool"].invoke({
                                    "question": question,
                                    "table_columns": vector_result
                                    })
        print(res["text"])

        table_columns = CustomParser.extract_columns(text=res["text"])

        new_state = {
            **state,
            "question_idx": idx + 1,
            "table_columns": state["table_columns"] + [table_columns],
            "results": state["results"] + [f"{idx}: 질의정제 완료"]
        }
    
        print(f"\n[KEYWORD] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)

    def nl2sql_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question_idx = state["current_question_idx"]
        question = state["split_questions"][question_idx]
        table_columns = state["table_columns"][question_idx]
        res = self.tools["SqlGenerateTool"].invoke({
                                    "question": question,
                                    "table_columns": table_columns
                                    })
        print(res["text"])

        sql = CustomParser.extract_sql_from_markdown(res["text"])

        if sql:
            new_state = {
                **state,
                "question_idx": idx + 1,
                "sql_queries": state["sql_queries"] + [sql],
                "results": state["results"] + [f"{idx}: NL2SQL 완료"]
            }
        else:
            new_state = {
                **state,
                "question_idx": idx + 1,
                "results": state["results"] + [f"{idx}: NL2SQL 실패"]
            }
        
        print(f"\n[NL2SQL] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)
        
    def execute_query_node(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question_idx = state["current_question_idx"]
        sql = state["sql_queries"][question_idx]
        res = self.tools["RunSqlTool"](sql)
        print(res)

        new_state = {
            **state,
            "question_idx": idx + 1,
            "query_results": state["query_results"] + [res],
            "results": state["results"] + [f"{idx}: RDB 조회 완료"]
        }
        try:
            print(f"\n[RUN QUERY] {json.dumps(new_state, indent=2, ensure_ascii=False)}")
        except Exception:
            print(f"\n[RUN QUERY] {new_state}")

        return cast(GraphState, new_state)
    
    def select_vectorDB(self, state: GraphState) -> GraphState:
        idx = state["question_idx"]
        question_idx = state["current_question_idx"]
        question = state["split_questions"][question_idx]
        # results = self.retriever.select_vectorDB(question=question)
        results = "[book_id, book_title, book_author, book_publisher, book_pub_date, book_price_standard, book_price_sales, book_sales_point, book_description, customerReviewRank, book_best_rank, book_category_id, book_isbn, book_category, book_stock]"
        
        new_state = {
            **state,
            "question_idx": idx + 1,
            "vector_result": state["vector_result"] + [results],
            "results": state["results"] + [f"{idx}: VectorDB 조회 완료"]
        }

        print(f"\n[VECTOR] {json.dumps(new_state, indent=2, ensure_ascii=False)}")

        return cast(GraphState, new_state)