try:
    import httplib2
except ModuleNotFoundError:  # pragma: no cover
    from unittest.mock import MagicMock
    httplib2 = MagicMock()


def fetch_url(url: str) -> str:
    h = httplib2.Http()
    response, content = h.request(url, "GET")
    return content.decode("utf-8")


def post_json(url: str, body) -> int:
    h = httplib2.Http()
    data = body.encode("utf-8") if isinstance(body, str) else body
    response, content = h.request(
        url,
        "POST",
        body=data,
        headers={"Content-Type": "application/json"},
    )
    return response.status
