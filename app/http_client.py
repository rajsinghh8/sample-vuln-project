try:
    import httplib2
    _USE_HTTPLIB2 = True
except ImportError:
    _USE_HTTPLIB2 = False
    from unittest.mock import MagicMock as _MagicMock
    httplib2 = _MagicMock()
    import urllib.request
    import urllib.error


def fetch_url(url: str) -> str:
    if _USE_HTTPLIB2:
        http = httplib2.Http()
        response, content = http.request(url, "GET")
        return content.decode("utf-8")
    else:
        with urllib.request.urlopen(url) as resp:
            return resp.read().decode("utf-8")


def post_json(url: str, body: str) -> int:
    if _USE_HTTPLIB2:
        http = httplib2.Http()
        response, content = http.request(
            url, "POST", body=body, headers={"Content-Type": "application/json"},
        )
        return response.status
    else:
        data = body.encode("utf-8") if isinstance(body, str) else body
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status
        except urllib.error.HTTPError as e:
            return e.code
