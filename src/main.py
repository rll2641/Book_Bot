from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.db.chroma_manager import ChromaDBManager
from src.agent.json_langgraph_system import JsonBookSearchGraph
from src.model.response_model import ApiResponse
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="📚 도서 검색 챗봇", version="1.0.0")

search_graph = None

@app.on_event("startup")
async def startup_event():
    """앱 시작 시 초기화"""
    global search_graph
    try:
        chroma_manager = ChromaDBManager()
        search_graph = JsonBookSearchGraph(chroma_manager)
        print("✅ 도서 검색 시스템이 성공적으로 초기화되었습니다.")
    except Exception as e:
        print(f"❌ 시스템 초기화 실패: {e}")
        raise

# HTML 페이지 반환
@app.get("/", response_class=HTMLResponse)
async def chatbot_page():
    """챗봇 메인 페이지"""
    # 위에서 만든 HTML 내용을 직접 반환
    html_content = """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>📚 도서 검색 챗봇</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .chat-container {
            width: 90%;
            max-width: 800px;
            height: 90vh;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.2);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .chat-header {
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            padding: 20px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: bold;
        }

        .chat-messages {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
            background: #f8f9fa;
        }

        .message {
            margin-bottom: 15px;
            display: flex;
            align-items: flex-start;
        }

        .message.user {
            justify-content: flex-end;
        }

        .message.bot {
            justify-content: flex-start;
        }

        .message-bubble {
            max-width: 70%;
            padding: 12px 16px;
            border-radius: 18px;
            word-wrap: break-word;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
            white-space: pre-wrap;
        }

        .message.user .message-bubble {
            background: #007bff;
            color: white;
            border-bottom-right-radius: 4px;
        }

        .message.bot .message-bubble {
            background: white;
            color: #333;
            border-bottom-left-radius: 4px;
            border-left: 4px solid #667eea;
        }

        .message-info {
            font-size: 0.8rem;
            margin-top: 5px;
            opacity: 0.7;
        }

        .user .message-info {
            text-align: right;
            color: #666;
        }

        .bot .message-info {
            color: #999;
        }

        .loading {
            display: none;
            align-items: center;
            gap: 10px;
            padding: 10px 16px;
            background: white;
            border-radius: 18px;
            border-left: 4px solid #667eea;
            max-width: 200px;
        }

        .loading.show {
            display: flex;
        }

        .typing-indicator {
            display: flex;
            gap: 4px;
        }

        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #667eea;
            animation: typing 1.4s infinite ease-in-out;
        }

        .dot:nth-child(2) {
            animation-delay: 0.2s;
        }

        .dot:nth-child(3) {
            animation-delay: 0.4s;
        }

        @keyframes typing {
            0%, 60%, 100% {
                transform: translateY(0);
            }
            30% {
                transform: translateY(-10px);
            }
        }

        .chat-input {
            padding: 20px;
            background: white;
            border-top: 1px solid #eee;
        }

        .input-group {
            display: flex;
            gap: 10px;
        }

        .chat-input input {
            flex: 1;
            padding: 12px 16px;
            border: 2px solid #e9ecef;
            border-radius: 25px;
            font-size: 1rem;
            outline: none;
            transition: border-color 0.3s;
        }

        .chat-input input:focus {
            border-color: #667eea;
        }

        .chat-input button {
            padding: 12px 20px;
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 1rem;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            min-width: 80px;
        }

        .chat-input button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }

        .chat-input button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .metadata {
            font-size: 0.85rem;
            color: #666;
            margin-top: 8px;
            padding: 8px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 3px solid #28a745;
        }

        .welcome-message {
            text-align: center;
            color: #666;
            padding: 40px 20px;
            font-style: italic;
        }

        @media (max-width: 768px) {
            .chat-container {
                width: 95%;
                height: 95vh;
                border-radius: 10px;
            }
            
            .message-bubble {
                max-width: 85%;
            }
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            📚 도서 검색 챗봇
        </div>

        <div class="chat-messages" id="chatMessages">
            <div class="welcome-message">
                안녕하세요! 도서를 검색해드리는 챗봇입니다.<br>
                찾고 싶은 책의 제목이나 저자명을 입력해주세요.
            </div>
        </div>

        <div class="chat-input">
            <div class="input-group">
                <input 
                    type="text" 
                    id="messageInput" 
                    placeholder="검색할 도서명이나 저자를 입력하세요..."
                    autocomplete="off"
                >
                <button id="sendButton" onclick="sendMessage()">
                    전송
                </button>
            </div>
        </div>
    </div>

    <script>
        const chatMessages = document.getElementById('chatMessages');
        const messageInput = document.getElementById('messageInput');
        const sendButton = document.getElementById('sendButton');

        messageInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        async function sendMessage() {
            const message = messageInput.value.trim();
            if (!message) return;

            addMessage(message, 'user');
            messageInput.value = '';
            
            sendButton.disabled = true;
            sendButton.textContent = '검색중...';

            showLoading();

            try {
                const formData = new FormData();
                formData.append('query', message);

                const response = await fetch('/api/search', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();
                hideLoading();

                if (result.status === 'success') {
                    addBotMessage(result.content);
                } else {
                    addMessage(`죄송합니다. 검색 중 오류가 발생했습니다: ${result.message}`, 'bot');
                }

            } catch (error) {
                hideLoading();
                addMessage('네트워크 오류가 발생했습니다. 다시 시도해주세요.', 'bot');
            } finally {
                sendButton.disabled = false;
                sendButton.textContent = '전송';
                messageInput.focus();
            }
        }

        function addMessage(text, sender) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${sender}`;

            const bubbleDiv = document.createElement('div');
            bubbleDiv.className = 'message-bubble';
            bubbleDiv.textContent = text;

            const timeDiv = document.createElement('div');
            timeDiv.className = 'message-info';
            timeDiv.textContent = new Date().toLocaleTimeString();

            messageDiv.appendChild(bubbleDiv);
            messageDiv.appendChild(timeDiv);
            chatMessages.appendChild(messageDiv);

            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function addBotMessage(data) {
            const messageDiv = document.createElement('div');
            messageDiv.className = 'message bot';

            const bubbleDiv = document.createElement('div');
            bubbleDiv.className = 'message-bubble';
            
            const responseText = document.createElement('div');
            responseText.textContent = data.final_response;
            bubbleDiv.appendChild(responseText);

            if (data.metadata) {
                const metadataDiv = document.createElement('div');
                metadataDiv.className = 'metadata';
                
                const metaInfo = [];
                metaInfo.push(`🛤️ 경로: ${data.metadata.workflow_path}`);
                metaInfo.push(`⏱️ 실행시간: ${data.metadata.execution_time_ms}ms`);
                metaInfo.push(`🔧 소스: ${data.metadata.sources_used.join(', ')}`);
                metaInfo.push(`📊 노드: ${data.metadata.total_nodes_executed}개 실행`);
                
                metadataDiv.innerHTML = metaInfo.join('<br>');
                bubbleDiv.appendChild(metadataDiv);
            }

            const timeDiv = document.createElement('div');
            timeDiv.className = 'message-info';
            timeDiv.textContent = new Date().toLocaleTimeString();

            messageDiv.appendChild(bubbleDiv);
            messageDiv.appendChild(timeDiv);
            chatMessages.appendChild(messageDiv);

            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function showLoading() {
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message bot';
            loadingDiv.id = 'loadingMessage';

            const loadingBubble = document.createElement('div');
            loadingBubble.className = 'loading show';
            loadingBubble.innerHTML = `
                <span>검색 중입니다</span>
                <div class="typing-indicator">
                    <div class="dot"></div>
                    <div class="dot"></div>
                    <div class="dot"></div>
                </div>
            `;

            loadingDiv.appendChild(loadingBubble);
            chatMessages.appendChild(loadingDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function hideLoading() {
            const loadingMessage = document.getElementById('loadingMessage');
            if (loadingMessage) {
                loadingMessage.remove();
            }
        }

        window.addEventListener('load', function() {
            messageInput.focus();
        });
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)

# API 엔드포인트
@app.post("/api/search")
async def api_search(request: Request):
    """검색 API 엔드포인트"""
    try:
        form_data = await request.form()
        query = form_data.get("query", "").strip()
        
        if not query:
            raise HTTPException(status_code=400, detail="검색어를 입력해주세요.")
        
        if not search_graph:
            raise HTTPException(status_code=500, detail="검색 시스템이 초기화되지 않았습니다.")
        
        # 검색 실행
        result = search_graph.search(query)
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        return ApiResponse.error(
            message=f"검색 중 오류가 발생했습니다: {str(e)}",
            error_code="SEARCH_ERROR"
        )

if __name__ == "__main__":
    uvicorn.run(
        "main:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True,
        log_level="info"
    )