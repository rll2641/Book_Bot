from typing import Dict, Any
import time

from graph.state.graph_state import GraphState


class ResponseNode:
    
    def format_final_response_node(self, state: GraphState) -> Dict[str, Any]:
            """최종 응답 포맷팅 노드"""
            node_start_time = time.time()
            
            final_response = self._create_final_response(
                state["original_input"],
                state.get("retriever_result", {}),
                state.get("aladin_result", []),
                state.get("query_results", ""),
                state["has_books"]
            )
            
            execution_time = (time.time() - node_start_time) * 1000
            
            return {
                "final_response": final_response
            }
        
    def _create_final_response(self, query: str, retriever_result: Dict[str, Any], 
                                aladin_result: list[Dict[str, Any]], query_result, has_books: bool) -> str:
        """최종 응답 생성 (기존과 동일)"""
        response_parts = []
        
        response_parts.append(f"📚 '{query}'에 대한 검색 결과\n")
        response_parts.append("=" * 50 + "\n")
        
        if has_books:
            response_parts.append("🎯 **내부 데이터베이스에서 관련 도서를 찾았습니다!**\n\n")
            if retriever_result and retriever_result.get("success"):
                response_parts.append(retriever_result["response"])
            elif query_result:
                response_parts.append(str(query_result))
            response_parts.append(f"\n📍 **검색 소스**: 내부 데이터베이스")
        else:
            response_parts.append("🔍 **내부 데이터베이스에서 찾지 못했습니다.**\n")
            response_parts.append("🌐 **알라딘 API에서 최신 도서 정보를 검색했습니다:**\n\n")
            
            # if aladin_result and aladin_result.get("success"):
            #     response_parts.append(aladin_result["response"])
            #     response_parts.append(f"\n📍 **검색 소스**: 알라딘 API (최신 정보)")
            if aladin_result:
                response_parts.append(aladin_result)
                response_parts.append(f"\n📍 **검색 소스**: 알라딘 API (최신 정보)")
            else:
                response_parts.append("❌ 죄송합니다. 어떤 검색 방법으로도 관련 도서를 찾을 수 없었습니다.\n")
                response_parts.append("💡 **다른 키워드로 다시 시도해보세요.**")
        
        response_parts.append("\n\n" + "-" * 50)
        response_parts.append("\n💡 **도움말**: 더 구체적인 검색을 원하시면 저자명, 출판사, 또는 구체적인 주제어를 사용해보세요!")
        
        return str(response_parts)
    
    