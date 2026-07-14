"""
Tests for app/http_client.py

Covers httplib2 usage (upgraded 0.9.2 → 0.32.0):
  - fetch_url   : GET request, returns decoded body
  - post_json   : POST request with JSON body, returns HTTP status code
"""

import pytest
from unittest.mock import MagicMock, patch, call


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int = 200) -> MagicMock:
    """Return a mock httplib2 Response-like object with a .status attribute."""
    resp = MagicMock()
    resp.status = status
    return resp


# ---------------------------------------------------------------------------
# fetch_url
# ---------------------------------------------------------------------------

class TestFetchUrl:
    """Tests for http_client.fetch_url"""

    def test_returns_decoded_body_on_200(self):
        """Happy path: 200 OK, body decoded from UTF-8."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        mock_content = b"Hello, World!"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com/api")

        assert result == "Hello, World!"

    def test_creates_new_http_instance_per_call(self):
        """Each call to fetch_url should create its own httplib2.Http instance."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        mock_content = b"data"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            fetch_url("http://example.com/a")
            fetch_url("http://example.com/b")

        assert MockHttp.call_count == 2

    def test_passes_get_method_to_request(self):
        """fetch_url must issue an HTTP GET."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        mock_content = b"ok"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            fetch_url("http://example.com/resource")

            instance.request.assert_called_once_with(
                "http://example.com/resource", "GET"
            )

    def test_returns_unicode_string(self):
        """Result must be a str (decoded), not bytes."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        mock_content = "Héllo wörld".encode("utf-8")

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com/unicode")

        assert isinstance(result, str)
        assert result == "Héllo wörld"

    def test_empty_body_returns_empty_string(self):
        """A 204/empty body should still return an empty string, not crash."""
        from app.http_client import fetch_url

        mock_response = _make_response(204)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com/empty")

        assert result == ""

    def test_large_response_body(self):
        """fetch_url should handle large payloads without issue."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        large_body = ("x" * 10_000).encode("utf-8")

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, large_body)

            result = fetch_url("http://example.com/big")

        assert len(result) == 10_000

    def test_propagates_httplib2_exception(self):
        """Network errors raised by httplib2.Http.request should bubble up."""
        from app.http_client import fetch_url
        import httplib2

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "Unable to find the server"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                fetch_url("http://does-not-exist.example.com/")

    def test_json_response_body(self):
        """fetch_url is content-agnostic – JSON body decoded correctly."""
        from app.http_client import fetch_url

        mock_response = _make_response(200)
        json_bytes = b'{"key": "value"}'

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, json_bytes)

            result = fetch_url("http://example.com/json")

        assert result == '{"key": "value"}'


# ---------------------------------------------------------------------------
# post_json
# ---------------------------------------------------------------------------

class TestPostJson:
    """Tests for http_client.post_json"""

    def test_returns_status_code_on_success(self):
        """Happy path: POST succeeds, integer status code returned."""
        from app.http_client import post_json

        mock_response = _make_response(201)
        mock_content = b'{"id": 1}'

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            status = post_json("http://example.com/api", '{"topic": "AI"}')

        assert status == 201

    def test_passes_post_method_to_request(self):
        """post_json must use the POST HTTP method."""
        from app.http_client import post_json

        mock_response = _make_response(200)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            post_json("http://example.com/api", '{}')

            args, kwargs = instance.request.call_args
            assert args[1] == "POST"

    def test_passes_body_to_request(self):
        """The body argument must be forwarded verbatim to httplib2."""
        from app.http_client import post_json

        payload = '{"topic": "machine learning"}'
        mock_response = _make_response(200)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            post_json("http://example.com/api", payload)

            _, kwargs = instance.request.call_args
            assert kwargs["body"] == payload

    def test_sends_json_content_type_header(self):
        """post_json must set Content-Type: application/json."""
        from app.http_client import post_json

        mock_response = _make_response(200)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            post_json("http://example.com/api", "{}")

            _, kwargs = instance.request.call_args
            assert kwargs["headers"]["Content-Type"] == "application/json"

    def test_returns_integer_status(self):
        """Return value must be an int (not a string or mock attribute)."""
        from app.http_client import post_json

        mock_response = _make_response(422)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            status = post_json("http://example.com/api", "{}")

        assert isinstance(status, int)
        assert status == 422

    @pytest.mark.parametrize("http_status", [200, 201, 400, 401, 403, 404, 500, 503])
    def test_various_status_codes(self, http_status):
        """post_json should faithfully return whatever status code httplib2 reports."""
        from app.http_client import post_json

        mock_response = _make_response(http_status)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            status = post_json("http://example.com/api", "{}")

        assert status == http_status

    def test_creates_new_http_instance_per_call(self):
        """Each call to post_json should create its own httplib2.Http instance."""
        from app.http_client import post_json

        mock_response = _make_response(200)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            post_json("http://example.com/api", "{}")
            post_json("http://example.com/api", "{}")

        assert MockHttp.call_count == 2

    def test_propagates_httplib2_exception(self):
        """Network errors from httplib2.Http.request should bubble up."""
        from app.http_client import post_json
        import httplib2

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "Server not found"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                post_json("http://does-not-exist.example.com/", "{}")

    def test_correct_url_forwarded(self):
        """The URL argument must be forwarded to httplib2 unchanged."""
        from app.http_client import post_json

        target_url = "https://api.example.com/v2/articles"
        mock_response = _make_response(201)
        mock_content = b""

        with patch("httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            post_json(target_url, "{}")

            args, _ = instance.request.call_args
            assert args[0] == target_url
