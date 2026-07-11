import httplib2


def fetch_url(url: str) -> str:
    http = httplib2.Http()
    response, content = http.request(url, "GET")
    return content.decode("utf-8")


def post_json(url: str, body: str) -> int:
    http = httplib2.Http()
    response, content = http.request(
        url, "POST", body=body, headers={"Content-Type": "application/json"},
    )
    return response.status
