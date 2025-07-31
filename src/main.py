from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

from src.service.llm_service import run_langgraph

app = FastAPI()

# 정적 파일 (CSS, JS) 서빙 - 현재 디렉토리 기준
app.mount("/src/webapp/static", StaticFiles(directory="src/webapp/static"), name="static")

# 템플릿 설정 - 현재 디렉토리 기준
templates = Jinja2Templates(directory="src/webapp/templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# 세션별 대화 기록 저장 (메모리)
conversation_sessions = {}

from datetime import datetime
from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id
    user_message = request.message

    # 해당 세션의 대화 기록 가져오기
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = []

    history = conversation_sessions[session_id]

    # LangGraph 실행 함수 호출 → 질문 처리 및 응답 생성
    bot_response = await run_langgraph(request.message)

    # bot_response = f"세션 {session_id}에서 '{user_message}' 메시지를 받았습니다. 대화 기록: {len(history)}개"

    # 대화 기록에 저장
    conversation_sessions[session_id].append({
        "user": user_message,
        "bot": bot_response,
        "timestamp": datetime.now().isoformat()
    })

    return {"response": bot_response}

uvicorn.run(app, host="127.0.0.1", port=8001)

