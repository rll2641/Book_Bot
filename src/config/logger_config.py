import logging
import inspect

'''
    클래스 정의 : 전역으로 사용할 로거 설정
    메서드 정의 :
        setup : 플래그를 세워서, 설정을 한 번만
        get : 호출한 파일의 일름 찾기
'''
class Logger:
    
    _setup_done = False
    
    @classmethod
    def setup(cls):
        
        if not cls._setup_done:
            logging.basicConfig(
                level = logging.INFO,
                format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            cls._setup_done = True
            
    @classmethod
    def get(cls, name=None):
        
        cls.setup()
        
        if name is None:
            name = inspect.currentframe().f_back.f_globals.get('__name__', 'app')
        
        return logging.getLogger(name)