# 토이 프로젝트 4 : 챗봇을 넘어 콜봇으로 based on AI (RAG + LLM)

### [프로젝트 개요] 
- **프로젝트 명** : 챗봇을 넘어 콜봇으로 based on AI (RAG + LLM)
- **상세 내용 :** [프로젝트 RFP 노션 링크](https://www.notion.so/Toy-Project-4-22f9047c353d80fea377d6a4c4b23415?source=copy_link)

## 소개
온라인 서점에서 자연어로 도서를 검색할 수 있는 챗봇

## 목차
- [기술 스택](#기술스택)
- [설계 문서](#설계문서)
- [스크린샷](#스크린샷)

## 기술스택 및 버전
- Python 3.11.9
- LLM framework: LangChain 0.3.26 LangGraph 0.5.4
- Web Server: FastAPI 0.116.1
- View: Jinja2 3.1.6
- RDB : MySQL 8.0.42
- Vector DB: ChromaDB 1.0.15

## 설계문서
- 시스템 아키텍처
![시스템 아키텍처](docs/architecture.png)
- ER 다이어그램
![ER 다이어그램](docs/ERD.png)
- [유저 시나리오](docs/설계%20문서%20-%20User%20Scenario.pdf)
- [요구사항 정의서](docs/설계%20문서%20-%20요구사항%20정의서.pdf)
- [요구사항 분석서](docs/설계%20문서%20-%20요구사항%20분석서.pdf)
- [테스트 계획서](docs/설계%20문서%20-%20테스트%20계획서.pdf)

## 스크린샷
![](docs/screenshot.png)