import pytest
from db.rdb.db_pool import DBPool
from mysql.connector import errors

@pytest.fixture(scope="module")
def db_pool():
    return DBPool()

def test_select_one(db_pool):
    """
    간단히 SELECT 1 쿼리를 실행해서 커넥션과 쿼리 수행이 정상 동작하는지 확인
    """
    conn = db_pool.get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        result = cursor.fetchone()
        assert result is not None, "결과가 None 입니다"
        assert result[0] == 1, f"예상 1, 실제 {result[0]}"
    finally:
        cursor.close()
        conn.close()

def test_invalid_query(db_pool):
    """
    잘못된 쿼리 실행 시 적절히 예외가 발생하는지 검증
    """
    conn = db_pool.get_connection()
    try:
        cursor = conn.cursor()
        with pytest.raises(errors.ProgrammingError):
            cursor.execute("SELECT * FROM non_existing_table")
    finally:
        cursor.close()
        conn.close()
