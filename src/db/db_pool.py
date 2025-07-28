from mysql.connector import pooling

class DBPool:
    _instance = None
    _pool = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DBPool, cls).__new__(cls)
            cls._instance._pool = pooling.MySQLConnectionPool(
                pool_name="mypool",
                pool_size=20,
                pool_reset_session=True,
                host="3.34.134.19",
                user="common",
                password="1234",
                database="bookstore"
            )
        return cls._instance

    def get_connection(self):
        if self._pool:
            return self._pool.get_connection()
        else:
            raise Exception("No DB connection")