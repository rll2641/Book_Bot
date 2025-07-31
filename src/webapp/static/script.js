class ChatBot {
    constructor() {
        this.sessionId = 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);

        this.messagesContainer = document.getElementById('chatMessages');
        this.messageInput = document.getElementById('messageInput');
        this.sendButton = document.getElementById('sendButton');
        this.typingIndicator = document.getElementById('typingIndicator');
        this.exampleQuestions = document.getElementById('exampleQuestions');
        this.questionTab = document.getElementById('questionTab');
        this.hasStartedChat = false;
        this.questionsVisible = true;

        this.initializeEventListeners();
        this.loadPreviousConversations();
    }

    initializeEventListeners() {
        // 전송 버튼 클릭
        this.sendButton.addEventListener('click', () => this.handleSendMessage());

        // 엔터키 입력
        this.messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.handleSendMessage();
            }
        });

        // 입력 필드 포커스 시 스크롤
        this.messageInput.addEventListener('focus', () => {
            setTimeout(() => this.scrollToBottom(), 100);
        });

        // 예시 질문 버튼 클릭 이벤트
        const questionButtons = document.querySelectorAll('.question-btn');
        questionButtons.forEach(button => {
            button.addEventListener('click', () => {
                const question = button.getAttribute('data-question');
                this.handleExampleQuestion(question);
            });
        });

        // 질문 탭 클릭 이벤트
        this.questionTab.addEventListener('click', () => {
            this.toggleQuestions();
        });
    }

    handleExampleQuestion(question) {
        // 입력창에 질문 넣고 자동으로 전송
        this.messageInput.value = question;
        this.handleSendMessage();
    }

    handleSendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;

        // 첫 메시지일 때 예시 질문 숨기기
        if (!this.hasStartedChat) {
            this.hideExampleQuestions();
            this.hasStartedChat = true;
        }

        // 사용자 메시지 추가
        this.addMessage(message, 'user');
        this.messageInput.value = '';

        this.showTypingIndicator();

        // setTimeout 제거하고 서버 응답이 올 때까지 계속 표시
        this.addBotResponse(message).finally(() => {
            this.hideTypingIndicator();
        });
    }

    hideExampleQuestions() {
        this.exampleQuestions.classList.add('hidden');
        this.questionsVisible = false;
        setTimeout(() => {
            this.exampleQuestions.style.display = 'none';
            // 탭 보이기
            this.questionTab.style.display = 'block';
        }, 300);
    }

    toggleQuestions() {
        if (this.questionsVisible) {
            // 질문 숨기기
            this.exampleQuestions.classList.add('hidden');
            this.questionsVisible = false;
            this.questionTab.classList.remove('active');
            setTimeout(() => {
                this.exampleQuestions.style.display = 'none';
            }, 300);
        } else {
            // 질문 보이기
            this.exampleQuestions.style.display = 'block';
            this.questionsVisible = true;
            this.questionTab.classList.add('active');
            setTimeout(() => {
                this.exampleQuestions.classList.remove('hidden');
            }, 10);
        }
    }

    addMessage(text, sender) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}`;

        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.textContent = sender === 'user' ? '😊' : '🤖';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.innerHTML = text;

        if (sender === 'user') {
            messageDiv.appendChild(bubble);
            messageDiv.appendChild(avatar);
        } else {
            messageDiv.appendChild(avatar);
            messageDiv.appendChild(bubble);
        }

        this.messagesContainer.appendChild(messageDiv);
        this.scrollToBottom();
    }

    async addBotResponse(userMessage) {
        try {
            console.log('서버로 요청 보냄:', userMessage); // 디버그용

            // 현재 세션의 대화 히스토리 가져오기
            const conversations = this.getCurrentConversations();

            // 서버에 실제 요청 보내기
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    session_id: this.sessionId,
                    message: userMessage,
                    conversation_history: conversations  // Key-Value 히스토리 전달
                })
            });

            console.log('서버 응답 상태:', response.status); // 디버그용

            if (!response.ok) {
                throw new Error(`서버 응답 오류: ${response.status}`);
            }

            const data = await response.json();
            console.log('서버 응답 데이터:', data); // 디버그용

            // 새 대화를 로컬스토리지에 저장
            const newConversation = {
                request: userMessage,
                response: data.response,
                timestamp: data.timestamp
            };

            conversations.push(newConversation);
            this.saveSession(this.sessionId, conversations);
            console.log('localStorage에 저장됨:', conversations.length, '개 대화'); // 디버그용

            this.addMessage(data.response, 'bot');

        } catch (error) {
            console.error('서버 연결 실패:', error);
            this.addMessage('죄송합니다. 서버 연결에 문제가 발생했습니다. 잠시 후 다시 시도해주세요.', 'bot');
        }
    }

    showTypingIndicator() {
        this.typingIndicator.style.display = 'block';
        this.scrollToBottom();
    }

    hideTypingIndicator() {
        this.typingIndicator.style.display = 'none';
    }

    scrollToBottom() {
        setTimeout(() => {
            this.messagesContainer.scrollTop = this.messagesContainer.scrollHeight;
        }, 50);
    }

    // 로컬스토리지 관리 함수들
    getCurrentConversations() {
        const SESSION_STORAGE_KEY = 'keyvalue_chat_sessions';
        const sessions = JSON.parse(localStorage.getItem(SESSION_STORAGE_KEY) || '{}');
        return sessions[this.sessionId] || [];
    }

    saveSession(sessionId, conversations) {
        const SESSION_STORAGE_KEY = 'keyvalue_chat_sessions';
        const sessions = JSON.parse(localStorage.getItem(SESSION_STORAGE_KEY) || '{}');
        sessions[sessionId] = conversations;
        localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(sessions));
    }

    // 페이지 로드 시 기존 대화 복원
    loadPreviousConversations() {
        const conversations = this.getCurrentConversations();
        conversations.forEach(conv => {
            this.addMessage(conv.request, 'user');
            this.addMessage(conv.response, 'bot');
        });

        if (conversations.length > 0) {
            this.hasStartedChat = true;
            this.hideExampleQuestions();
        }
    }

    // 저장 상태 확인 함수 (디버깅용)
    checkStorageStatus() {
        const sessions = JSON.parse(localStorage.getItem('keyvalue_chat_sessions') || '{}');
        console.log('현재 저장된 세션들:', sessions);
        console.log('현재 세션 대화 수:', sessions[this.sessionId]?.length || 0);
    }

    // 새 세션 시작
    startNewSession() {
        this.sessionId = 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
        this.messagesContainer.innerHTML = '';
        this.hasStartedChat = false;
        this.questionsVisible = true;
        this.exampleQuestions.style.display = 'block';
        this.exampleQuestions.classList.remove('hidden');
        this.questionTab.style.display = 'none';
        console.log('새 세션 시작:', this.sessionId);
    }

    // 현재 세션 내보내기
    exportCurrentSession() {
        const conversations = this.getCurrentConversations();
        const data = {
            session_id: this.sessionId,
            conversations: conversations,
            exported_at: new Date().toISOString()
        };

        const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `chat_session_${this.sessionId.substring(8, 16)}.json`;
        a.click();
        URL.revokeObjectURL(url);
    }
}

// 페이지 로드 시 챗봇 초기화
document.addEventListener('DOMContentLoaded', () => {
    const chatbot = new ChatBot();

    // 전역에서 접근 가능하도록 설정 (디버깅용)
    window.chatbot = chatbot;

    // 콘솔에서 사용할 수 있는 디버깅 함수들
    window.checkStorage = () => chatbot.checkStorageStatus();
    window.newSession = () => chatbot.startNewSession();
    window.exportSession = () => chatbot.exportCurrentSession();

    console.log('ChatBot 초기화 완료!');
    console.log('디버깅 명령어:');
    console.log('- checkStorage(): 저장 상태 확인');
    console.log('- newSession(): 새 세션 시작');
    console.log('- exportSession(): 현재 세션 내보내기');
});