"""
Tests for app/http_client.py

Exercises httplib2 usage (upgraded 0.9.2 → 0.10.3):
  - fetch_url  : GET request, decodes response body
  - post_json  : POST request with JSON body, returns HTTP status code

All network I/O is mocked so no real HTTP calls are made.
"""

import pytest
from unittest.mock import MagicMock, patch, call

import httplib2

from app.http_client import fetch_url, post_json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int = 200) -> MagicMock:
    """Return a mock that looks like an httplib2.Response."""
    resp = MagicMock(spec=httplib2.Response)
    resp.status = status
    return resp


# ---------------------------------------------------------------------------
# fetch_url
# ---------------------------------------------------------------------------

class TestFetchUrl:
    """Tests for fetch_url(url) -> str"""

    def test_returns_decoded_content(self):
        """Happy path: response body is correctly UTF-8 decoded."""
        url = "http://example.com/page"
        body = b"Hello, world!"
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, body)

            result = fetch_url(url)

        assert result == "Hello, world!"

    def test_calls_get_method(self):
        """Verifies that Http.request is called with method='GET'."""
        url = "http://example.com/api"
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"data")

            fetch_url(url)

            instance.request.assert_called_once_with(url, "GET")

    def test_creates_new_http_instance(self):
        """A fresh httplib2.Http() instance is created per call."""
        url = "http://example.com/"
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"ok")

            fetch_url(url)

            MockHttp.assert_called_once_with()

    def test_unicode_content_decoded_correctly(self):
        """Multi-byte UTF-8 characters are decoded without error."""
        url = "http://example.com/unicode"
        unicode_body = "日本語テスト".encode("utf-8")
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, unicode_body)

            result = fetch_url(url)

        assert result == "日本語テスト"

    def test_empty_body_returns_empty_string(self):
        """An empty response body decodes to an empty string."""
        url = "http://example.com/empty"
        mock_resp = _make_response(204)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            result = fetch_url(url)

        assert result == ""

    def test_http_request_raises_exception_propagates(self):
        """Network errors raised by httplib2 propagate to the caller."""
        url = "http://unreachable.invalid/"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "Unable to find the server"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                fetch_url(url)

    def test_large_response_body(self):
        """Large payloads are decoded and returned in full."""
        url = "http://example.com/large"
        large_body = (b"x" * 100_000)
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, large_body)

            result = fetch_url(url)

        assert len(result) == 100_000
        assert result == "x" * 100_000


# ---------------------------------------------------------------------------
# post_json
# ---------------------------------------------------------------------------

class TestPostJson:
    """Tests for post_json(url, body) -> int"""

    def test_returns_status_code_200(self):
        """Happy path: POST succeeds and returns HTTP 200."""
        url = "http://example.com/api"
        body = '{"key": "value"}'
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            status = post_json(url, body)

        assert status == 200

    def test_returns_status_code_201(self):
        """POST returns 201 Created when the server responds with it."""
        url = "http://example.com/resource"
        body = '{"name": "test"}'
        mock_resp = _make_response(201)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"created")

            status = post_json(url, body)

        assert status == 201

    def test_calls_post_method_with_correct_args(self):
        """Verifies Http.request is called with POST, correct body and headers."""
        url = "http://example.com/submit"
        body = '{"foo": "bar"}'
        mock_resp = _make_response(200)
        expected_headers = {"Content-Type": "application/json"}

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            post_json(url, body)

            instance.request.assert_called_once_with(
                url, "POST", body=body, headers=expected_headers
            )

    def test_creates_new_http_instance(self):
        """A fresh httplib2.Http() instance is created per call."""
        url = "http://example.com/api"
        body = "{}"
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            post_json(url, body)

            MockHttp.assert_called_once_with()

    def test_returns_404_status(self):
        """post_json correctly surfaces a 404 status code."""
        url = "http://example.com/missing"
        body = "{}"
        mock_resp = _make_response(404)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"Not Found")

            status = post_json(url, body)

        assert status == 404

    def test_returns_500_status(self):
        """post_json correctly surfaces a 500 status code."""
        url = "http://example.com/error"
        body = "{}"
        mock_resp = _make_response(500)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"Internal Server Error")

            status = post_json(url, body)

        assert status == 500

    def test_network_error_propagates(self):
        """Network errors raised inside httplib2 propagate to the caller."""
        url = "http://unreachable.invalid/"
        body = "{}"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "Unable to find the server"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                post_json(url, body)

    def test_empty_body(self):
        """An empty JSON body string is forwarded as-is."""
        url = "http://example.com/api"
        body = ""
        mock_resp = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            status = post_json(url, body)

        assert status == 200
        instance.request.assert_called_once_with(
            url, "POST", body=body, headers={"Content-Type": "application/json"}
        )

    def test_returns_integer_status(self):
        """The returned value is an integer (not a string or other type)."""
        url = "http://example.com/api"
        body = "{}"
        mock_resp = _make_response(202)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_resp, b"")

            status = post_json(url, body)

        assert isinstance(status, int)
