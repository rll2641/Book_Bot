from pydantic import BaseModel, Field
from typing import List, Optional
from src.model.response_model import ResponseStatus

class BookProcessResult(BaseModel):

    book_title: str = Field(default="Unknown")
    book_isbn: str = Field(default="Unknown")
    status: ResponseStatus
    message: str = ""
    chunks_stored: int = 0
    description_stored: int = 0
    metadata_stored: int = 0

    batch_number: Optional[int] = None

class VectorStoreResult(BaseModel):
    total_books: int = 0
    success_count: int = 0
    error_count: int = 0
    total_chunks: int = 0
    books: List[BookProcessResult] = Field(default_factory=list)
    
    @classmethod
    def create_empty(cls, total_books: int = 0) -> 'VectorStoreResult':
        return cls(total_books=total_books)
    
    def add_book_result(self, book_data: dict, status: ResponseStatus, message: str, 
                       chunks_stored: int = 0, description_stored: int = 0, 
                       metadata_stored: int = 0, batch_number: int = 1):

        book_result = BookProcessResult(
            book_title=book_data.get('book_title', 'Unknown'),
            book_isbn=book_data.get('book_isbn', 'Unknown'),
            status=status,
            message=message,
            chunks_stored=chunks_stored,
            description_stored=description_stored,
            metadata_stored=metadata_stored,
            batch_number=batch_number
        )
        
        if status == ResponseStatus.SUCCESS:
            self.success_count += 1
            self.total_chunks += chunks_stored
        else:
            self.error_count += 1
        
        self.books.append(book_result)
    
    def get_batch_summary(self, batch_number: int) -> dict:
        
        batch_books = [book for book in self.books if book.batch_number == batch_number]
        return {
            'batch_number': batch_number,
            'total_books': len(batch_books),
            'success_count': len([book for book in batch_books if book.status == ResponseStatus.SUCCESS]),
            'error_count': len([book for book in batch_books if book.status == ResponseStatus.ERROR]),
            'books': batch_books
        }