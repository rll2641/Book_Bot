from typing import Any, Dict
from datetime import datetime, date
import decimal

"""
    클래스 정의 : ChromaDB에서 지원하는 데이터 타입으로 변환
        
        ChromaDB에서 지원하는 데이터 타입 : 
            - str
            - int
            - float
            - bool
            - None
    
    메서드 정의 : 
        conversion_value : value의 type을 확인하여 conversion (단일 값 반환)
        conversion_metadata : metadata converion
"""

class ChromaDBConversion:
    
    @staticmethod
    def conversion_value(value: Any) -> Any:
        if value is None:
            return None
        elif isinstance(value, (str, int, float, bool)):
            return value
        elif isinstance(value, (datetime, date)):
            return value.replace(microsecond=0).isoformat()
        elif isinstance(value, decimal.Decimal):
            return float(value)
        elif isinstance(value, bytes):
            return value.decode('utf-8', errors='ignore')
        else :
            return str(value)
    
    @staticmethod
    def conversion_metadata(metadata: Dict[str, Any], exclude_keys: list = None) -> Dict[str, Any]:
        
        if exclude_keys is None:
            exclude_keys = ['embedding', 'text']
            
        conversion_metadata = {}    
            
        for key, value in metadata.items():
            
            if key in exclude_keys:
                continue
            
            conversion_value = ChromaDBConversion.conversion_value(value)
            
            if conversion_value is not None:
                conversion_metadata[str(key)] = conversion_value
                
        return conversion_metadata