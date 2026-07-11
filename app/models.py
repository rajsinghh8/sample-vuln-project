from pydantic import BaseModel


class ArticleRequest(BaseModel):
    topic: str
    max_length: int = 500


def validate_request(data: dict) -> ArticleRequest:
    return ArticleRequest.parse_obj(data)
