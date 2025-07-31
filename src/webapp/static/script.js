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

            // 서버 실패 시에도 로컬 응답으로 저장
            const conversations = this.getCurrentConversations();
            const localResponse = this.getBotResponse(userMessage);

            const newConversation = {
                request: userMessage,
                response: localResponse,
                timestamp: new Date().toISOString()
            };

            conversations.push(newConversation);
            this.saveSession(this.sessionId, conversations);
            console.log('로컬 응답으로 저장됨:', conversations.length, '개 대화'); // 디버그용

            this.addMessage(localResponse, 'bot');
        }
    }

    getBotResponse(userMessage) {
        const message = userMessage.toLowerCase();

        // 간단한 키워드 기반 응답
        if (message.includes('안녕') || message.includes('하이') || message.includes('헬로')) {
            return '안녕하세요! 😊 뽀짝 서점에 오신 걸 환영해요! 어떤 책을 찾고 계신가요?';
        }

        if (message.includes('파이썬') || message.includes('프로그래밍') || message.includes('코딩')) {
            return '파이썬 책을 찾고 계시는군요! 📖 초보자용부터 전문가용까지 다양한 책이 있어요. 어떤 수준의 책을 원하세요?';
        }

        if (message.includes('소설') || message.includes('로맨스') || message.includes('판타지')) {
            return '소설 추천해드릴게요! ✨ 요즘 인기 있는 로맨스 판타지는 어떠세요? 아니면 다른 장르를 원하시나요?';
        }

        if (message.includes('자기개발') || message.includes('인간관계') || message.includes('성장')) {
            return '자기개발 도서 추천해드릴게요! 🌟 인간관계, 리더십, 성공법칙 등 다양한 분야가 있어요. 어떤 부분에 관심이 있으신가요?';
        }

        if (message.includes('추천') || message.includes('뭐가 좋을까') || message.includes('모르겠어')) {
            return '추천해드릴게요! 🌟 어떤 분야에 관심이 있으신가요? 소설, 자기계발, 전문서적 등등 말씀해주세요!';
        }

        if (message.includes('가격') || message.includes('얼마') || message.includes('비용')) {
            return '가격 문의하셨네요! 💰 대부분의 책들이 정가 대비 10-20% 할인되고 있어요. 구체적인 책 제목을 알려주시면 정확한 가격을 확인해드릴게요!';
        }

        if (message.includes('배송') || message.includes('언제') || message.includes('받을')) {
            return '배송은 보통 1-2일 정도 걸려요! 📦 지역에 따라 조금 차이가 있을 수 있고, 오늘 주문하시면 내일까지 받으실 수 있어요!';
        }

        if (message.includes('고마워') || message.includes('감사') || message.includes('땡큐')) {
            return '별 말씀을요! 😊💕 더 궁금한 게 있으시면 언제든 물어보세요! 항상 도와드릴게요!';
        }

        if (message.includes('바이') || message.includes('안녕히') || message.includes('잘가')) {
            return '안녕히 가세요! 👋✨ 또 언제든 찾아와주세요! 좋은 책과 함께 행복한 하루 되세요!';
        }

        // 기본 응답들
        const defaultResponses = [
            '흥미로운 질문이네요! 🤔 좀 더 구체적으로 말씀해주시면 더 정확한 답변을 드릴 수 있을 것 같아요!',
            '음... 🤓 그런 내용도 있군요! 다른 방법으로 도와드릴까요?',
            '아하! 그렇군요! 📚 혹시 다른 키워드로 검색해보시는 건 어떨까요?',
            '재미있는 주제네요! ✨ 더 자세히 알려주시면 맞춤 추천해드릴게요!',
            '좋은 질문이에요! 🌟 저희 서점에서 관련 도서를 찾아보시는 건 어떨까요?'
        ];

        return defaultResponses[Math.floor(Math.random() * defaultResponses.length)];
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