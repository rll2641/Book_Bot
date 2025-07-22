from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from src.config.logger_config import Logger
import time
import torch
import os

load_dotenv()

'''
    클래스 정의 : 싱글톤&팩토리 모델 클래스
'''

class EmbeddingModelFactory:
    
    _instances = {}
    
    @classmethod
    def get_HuggingFace_model(cls, model_name: str):
        
        logger = Logger.get()
        
        if model_name not in cls._instances:
            logger.info(f"{model_name} 모델 생성...")
            
            if torch.backends.mps.is_available():
                device = "mps"
            else :
                device = "cpu"
                
            model_kwargs = {'device': device}
            
            cls._instances[model_name] = HuggingFaceEmbeddings(
                model_name = model_name,
                model_kwargs = model_kwargs
                # 벡터 정규화?
            )
            
            logger.info(f"{model_name} 모델 생성 완료.")

        return cls._instances[model_name]
    
    '''
        다른 모델 사용시 인스턴스 추가
    '''

'''
    추상 클래스 정의 : 임베딩 전략
    메서드 정의 : 
        embed_text : 단일 텍스트를 임베딩
        embed_batch : 배치 텍스트를 임베딩
        get_dimension : 임베딩 차원 반환
        get_model_name : 모델명 반환
'''
class EmbeddingStrategy(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        pass
    
'''
    클래스 정의 :
        추상 클래스 구현체 
    메서드 정의 : 
        embed_text : 단일 텍스트 문자를 임베딩 -> 단일 임베딩 벡터
        embed_batch : 문자열 리스트를 임베딩 -> 임베딩 벡터들의 리스트
'''
class BaseEmbeddingStrategy(EmbeddingStrategy):

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.embeddings = EmbeddingModelFactory.get_HuggingFace_model(model_name)

    def embed_text(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def get_model_name(self) -> str:
        return self.model_name

'''
    클래스 정의 :
        구체적인 구현체, 각 모델에 맞는 차원 삽입
'''
class MetaDataEmbeddingStrategy(BaseEmbeddingStrategy):
    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large-instruct")

    def get_dimension(self) -> int:
        return 1024

class DescriptionEmbeddingStrategy(BaseEmbeddingStrategy):
    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large-instruct")

    def get_dimension(self) -> int:
        return 1024
    
class QuestionEmbeddingStrategy(BaseEmbeddingStrategy):
    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large-instruct")

    def get_dimension(self) -> int:
        return 1024