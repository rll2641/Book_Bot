class ChatBot {
    constructor() {
          this.sessionId = 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);

    this.messagesContainer = document.getElementById('chatMessages');
    this.messageInput = document.getElementById('messageInput');
    this.sendButton = document.getElementById('sendButton');
    this.typingIndicator = document.getElementById('typingIndicator');

    this.initializeEventListeners();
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
    }

    handleSendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;

        // 사용자 메시지 추가
        this.addMessage(message, 'user');
        this.messageInput.value = '';

        // 봇 응답 준비
        this.showTypingIndicator();
        setTimeout(() => {
            this.hideTypingIndicator();
            this.addBotResponse(message);
        }, 1000 + Math.random() * 1000); // 1-2초 랜덤 딜레이
    }

    addMessage(text, sender) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}`;

        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.textContent = sender === 'user' ? '😊' : '🤖';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.textContent = text;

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
        // 서버에 실제 요청 보내기
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                session_id: this.sessionId,
                message: userMessage
            })
        });

        const data = await response.json();
        this.addMessage(data.response, 'bot');
    } catch (error) {
        console.error('Error:', error);
        this.addMessage('죄송해요, 오류가 발생했습니다. 😅', 'bot');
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
}

// 페이지 로드 시 챗봇 초기화
document.addEventListener('DOMContentLoaded', () => {
    new ChatBot();
});