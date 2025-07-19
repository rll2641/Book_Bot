import pytest
import os
import sys
from unittest.mock import Mock, patch

# 현재 디렉토리를 Python path에 추가
sys.path.insert(0, os.path.abspath('.'))

class TestChromaConnection:
    """ChromaDB 연결 테스트 (하드코딩된 값용)"""
    
    @patch('src.tools.chroma_manager.chromadb.HttpClient')
    def test_connection_success(self, mock_http_client):
        """연결 성공 테스트"""
        from src.tools.chroma_manager import ChromaDBManager
        
        # Mock 설정
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_http_client.return_value = mock_client
        
        # ChromaDBManager 생성
        manager = ChromaDBManager(create_collections=False)
        
        # 검증
        assert manager.client == mock_client
        assert manager.host == "3.35.26.133"
        assert manager.port == 8000
        assert manager.ssl == False
        
        # HttpClient 호출 확인
        mock_http_client.assert_called_once_with(
            host="3.35.26.133",
            port=8000,
            ssl=False
        )
        
        # heartbeat 호출 확인
        mock_client.heartbeat.assert_called_once()
    
    @patch('src.tools.chroma_manager.chromadb.HttpClient')
    def test_connection_with_ssl(self, mock_http_client):
        """SSL 옵션으로 연결 테스트"""
        from src.tools.chroma_manager import ChromaDBManager
        
        # Mock 설정
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_http_client.return_value = mock_client
        
        # SSL 옵션으로 ChromaDBManager 생성
        manager = ChromaDBManager(ssl=True, create_collections=False)
        
        # 검증
        assert manager.client == mock_client
        assert manager.host == "3.35.26.133"
        assert manager.port == 8000
        assert manager.ssl == True
        
        # HttpClient 호출 확인 (SSL=True)
        mock_http_client.assert_called_once_with(
            host="3.35.26.133",
            port=8000,
            ssl=True
        )
        
        # heartbeat 호출 확인
        mock_client.heartbeat.assert_called_once()
    
    @patch('src.tools.chroma_manager.chromadb.HttpClient')
    def test_connection_error(self, mock_http_client):
        """연결 오류 테스트"""
        from src.tools.chroma_manager import ChromaDBManager
        
        # Mock 설정 (heartbeat 실패)
        mock_client = Mock()
        mock_client.heartbeat.side_effect = Exception("연결 실패")
        mock_http_client.return_value = mock_client
        
        # ChromaDBManager 생성 시 예외 발생해야 함
        with pytest.raises(Exception):
            ChromaDBManager(create_collections=False)
    
    @patch('src.tools.chroma_manager.chromadb.HttpClient')
    def test_default_collections_setup(self, mock_http_client):
        """기본 컬렉션 설정 테스트"""
        from src.tools.chroma_manager import ChromaDBManager
        
        # Mock 설정
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_http_client.return_value = mock_client
        
        # ChromaDBManager 생성
        manager = ChromaDBManager(create_collections=False)
        
        # 기본 컬렉션 리스트 확인
        expected_collections = [
            'book_description',
            'book_metadata', 
            'user_question'
        ]
        
        assert manager.DEFAULT_COLLECTIONS == expected_collections
    
    @patch('src.tools.chroma_manager.chromadb.HttpClient')
    def test_client_creation_parameters(self, mock_http_client):
        """클라이언트 생성 파라미터 테스트"""
        from src.tools.chroma_manager import ChromaDBManager
        
        # Mock 설정
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_http_client.return_value = mock_client
        
        # ChromaDBManager 생성
        manager = ChromaDBManager(create_collections=False)
        
        # HttpClient가 올바른 파라미터로 호출되었는지 확인
        mock_http_client.assert_called_once_with(
            host="3.35.26.133",
            port=8000,
            ssl=False
        )
        
        # manager 속성 확인
        assert manager.host == "3.35.26.133"
        assert manager.port == 8000
        assert manager.ssl == False

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])