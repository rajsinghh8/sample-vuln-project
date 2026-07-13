"""
Tests for app/http_client.py
Exercises httplib2 usage (upgraded 0.9.2 → 0.32.0).
All network I/O is mocked — no real HTTP calls are made.
"""

import pytest
from unittest.mock import MagicMock, patch, call

import httplib2

from app.http_client import fetch_url, post_json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status: int = 200) -> MagicMock:
    """Return a mock that mimics an httplib2.Response object."""
    resp = MagicMock(spec=httplib2.Response)
    resp.status = status
    return resp


# ---------------------------------------------------------------------------
# fetch_url
# ---------------------------------------------------------------------------

class TestFetchUrl:
    """Tests for fetch_url()."""

    def test_returns_decoded_content_on_200(self):
        """Happy path: 200 OK returns decoded UTF-8 body."""
        mock_response = _make_response(200)
        mock_content = b"Hello, world!"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com")

        assert result == "Hello, world!"

    def test_issues_get_request(self):
        """fetch_url must use the GET method."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"ok")

            fetch_url("http://example.com/path")

            instance.request.assert_called_once_with("http://example.com/path", "GET")

    def test_creates_new_http_instance_per_call(self):
        """A fresh httplib2.Http() object should be created on each call."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"data")

            fetch_url("http://example.com")
            fetch_url("http://example.com")

            assert MockHttp.call_count == 2

    def test_decodes_utf8_multibyte_content(self):
        """Content containing multi-byte UTF-8 characters is decoded properly."""
        mock_response = _make_response(200)
        mock_content = "こんにちは".encode("utf-8")

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com")

        assert result == "こんにちは"

    def test_returns_empty_string_for_empty_body(self):
        """An empty byte response should produce an empty string."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            result = fetch_url("http://example.com")

        assert result == ""

    def test_propagates_httplib2_server_not_found_error(self):
        """Network-level errors raised by httplib2 should propagate."""
        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "Unable to find the server"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                fetch_url("http://nonexistent.invalid")

    def test_works_with_404_response(self):
        """fetch_url doesn't inspect status; it returns body regardless."""
        mock_response = _make_response(404)
        mock_content = b"Not Found"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, mock_content)

            result = fetch_url("http://example.com/missing")

        assert result == "Not Found"

    def test_large_response_body(self):
        """fetch_url should handle large response bodies without issue."""
        large_content = b"x" * 10_000
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, large_content)

            result = fetch_url("http://example.com/large")

        assert len(result) == 10_000


# ---------------------------------------------------------------------------
# post_json
# ---------------------------------------------------------------------------

class TestPostJson:
    """Tests for post_json()."""

    def test_returns_status_code_on_200(self):
        """Happy path: 200 status is returned."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b'{"ok": true}')

            status = post_json("http://example.com/api", '{"key": "value"}')

        assert status == 200

    def test_returns_201_created_status(self):
        """A 201 Created response code should be returned as-is."""
        mock_response = _make_response(201)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b'{"id": 1}')

            status = post_json("http://example.com/items", '{"name": "test"}')

        assert status == 201

    def test_returns_500_server_error_status(self):
        """500 status codes must be surfaced back to the caller."""
        mock_response = _make_response(500)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"Internal Server Error")

            status = post_json("http://example.com/api", "{}")

        assert status == 500

    def test_issues_post_request_with_correct_method(self):
        """post_json must send a POST request."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            post_json("http://example.com/api", '{"a": 1}')

            args, kwargs = instance.request.call_args
            assert args[1] == "POST"

    def test_sends_correct_url(self):
        """The URL passed to post_json must be forwarded to httplib2."""
        mock_response = _make_response(200)
        target_url = "http://api.example.com/v1/resource"

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            post_json(target_url, "{}")

            args, kwargs = instance.request.call_args
            assert args[0] == target_url

    def test_sends_json_body(self):
        """The body argument should be forwarded to httplib2.request."""
        mock_response = _make_response(200)
        payload = '{"topic": "AI"}'

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            post_json("http://example.com/api", payload)

            _, kwargs = instance.request.call_args
            assert kwargs.get("body") == payload

    def test_sends_content_type_json_header(self):
        """Content-Type: application/json header must be set."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            post_json("http://example.com/api", '{}')

            _, kwargs = instance.request.call_args
            headers = kwargs.get("headers", {})
            assert headers.get("Content-Type") == "application/json"

    def test_creates_new_http_instance_per_call(self):
        """A fresh httplib2.Http() object should be created on each call."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            post_json("http://example.com/api", "{}")
            post_json("http://example.com/api", "{}")

            assert MockHttp.call_count == 2

    def test_propagates_httplib2_network_error(self):
        """Network errors from httplib2 should propagate to the caller."""
        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.side_effect = httplib2.ServerNotFoundError(
                "DNS resolution failed"
            )

            with pytest.raises(httplib2.ServerNotFoundError):
                post_json("http://nonexistent.invalid/api", "{}")

    def test_returns_401_unauthorized_status(self):
        """401 Unauthorized should be returned without raising."""
        mock_response = _make_response(401)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"Unauthorized")

            status = post_json("http://example.com/secure", '{"token": "bad"}')

        assert status == 401

    def test_returns_integer_status(self):
        """post_json should always return an integer status code."""
        mock_response = _make_response(200)

        with patch("app.http_client.httplib2.Http") as MockHttp:
            instance = MockHttp.return_value
            instance.request.return_value = (mock_response, b"")

            status = post_json("http://example.com/api", "{}")

        assert isinstance(status, int)
