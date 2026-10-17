"""Tests for ticker validation, helpers, and news article processing."""

from unittest.mock import Mock, patch

import pytest

from aria.tools.search.finance import (
    YFinanceDataError,
    YFinanceValidationError,
    _get_ticker,
    _get_ticker_info,
    _process_news_article,
    _validate_ticker,
)

# ============================================================================
# Ticker Validation Tests
# ============================================================================


class TestTickerValidation:
    """Test ticker symbol validation."""

    def test_validate_ticker_success(self):
        """Test valid ticker symbols."""
        assert _validate_ticker("AAPL") == "AAPL"
        assert _validate_ticker("aapl") == "AAPL"
        assert _validate_ticker("  AAPL  ") == "AAPL"
        assert _validate_ticker("BRK.B") == "BRK.B"
        assert _validate_ticker("BRK-B") == "BRK-B"
        assert _validate_ticker("MSFT") == "MSFT"

    def test_validate_ticker_empty(self):
        """Test empty ticker validation."""
        with pytest.raises(YFinanceValidationError, match="cannot be empty"):
            _validate_ticker("")

        with pytest.raises(YFinanceValidationError, match="cannot be empty"):
            _validate_ticker("   ")

    def test_validate_ticker_invalid_type(self):
        """Test invalid ticker types."""
        with pytest.raises(YFinanceValidationError, match="cannot be empty"):
            _validate_ticker(None)

        with pytest.raises(YFinanceValidationError, match="must be a string"):
            _validate_ticker(123)

    def test_validate_ticker_invalid_format(self):
        """Test invalid ticker formats."""
        with pytest.raises(
            YFinanceValidationError, match="Invalid ticker symbol format"
        ):
            _validate_ticker("AAPL@")

        with pytest.raises(
            YFinanceValidationError, match="Invalid ticker symbol format"
        ):
            _validate_ticker("A" * 11)  # Too long

        with pytest.raises(
            YFinanceValidationError, match="Invalid ticker symbol format"
        ):
            _validate_ticker("AAPL MSFT")  # Space not allowed


# ============================================================================
# Helper Function Tests
# ============================================================================


class TestHelperFunctions:
    """Test helper functions."""

    def test_get_ticker(self):
        """Test _get_ticker returns yfinance Ticker object."""
        with patch("aria.tools.search.finance.yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value = Mock()
            result = _get_ticker("AAPL")
            mock_ticker.assert_called_once_with("AAPL")
            assert result is not None

    def test_get_ticker_info_success(self):
        """Test successful ticker info retrieval."""
        mock_ticker = Mock()
        mock_ticker.info = {"symbol": "AAPL", "price": 150.0}

        result = _get_ticker_info(mock_ticker, "AAPL")
        assert result == {"symbol": "AAPL", "price": 150.0}

    def test_get_ticker_info_empty(self):
        """Test ticker info with empty data."""
        mock_ticker = Mock()
        mock_ticker.info = {}

        with pytest.raises(YFinanceDataError, match="No information available"):
            _get_ticker_info(mock_ticker, "AAPL")

    def test_get_ticker_info_not_dict(self):
        """Test ticker info with non-dict data."""
        mock_ticker = Mock()
        mock_ticker.info = None

        with pytest.raises(YFinanceDataError, match="No information available"):
            _get_ticker_info(mock_ticker, "AAPL")

    def test_get_ticker_info_exception(self):
        """Test ticker info with exception."""
        mock_ticker = Mock()
        mock_ticker.info = property(
            lambda self: (_ for _ in ()).throw(Exception("Network error"))
        )

        with pytest.raises(YFinanceDataError, match="Failed to get ticker info"):
            _get_ticker_info(mock_ticker, "AAPL")

    # ============================================================================
    # News Article Processing Tests
    # ============================================================================


class TestNewsArticleProcessing:
    """Test news article processing."""

    def test_process_news_article_new_format(self):
        """Test processing article in new format."""
        article = {
            "content": {
                "title": "Test Title",
                "summary": "Test Summary",
                "pubDate": "2024-01-01",
                "canonicalUrl": {"url": "https://example.com"},
            },
            "source": "Test Source",
        }

        result = _process_news_article(article)
        assert result is not None
        assert result["title"] == "Test Title"
        assert result["summary"] == "Test Summary"
        assert result["published_date"] == "2024-01-01"
        assert result["url"] == "https://example.com"
        assert result["source"] == "Test Source"

    def test_process_news_article_direct_format(self):
        """Test processing article in direct format."""
        article = {
            "title": "Direct Title",
            "summary": "Direct Summary",
            "providerPublishTime": "2024-01-01",
            "link": "https://example.com",
            "publisher": "Direct Publisher",
        }

        result = _process_news_article(article)
        assert result is not None
        assert result["title"] == "Direct Title"
        assert result["summary"] == "Direct Summary"
        assert result["published_date"] == "2024-01-01"
        assert result["url"] == "https://example.com"
        assert result["source"] == "Direct Publisher"

    def test_process_news_article_missing_fields(self):
        """Test processing article with missing fields."""
        article = {"content": {}}

        result = _process_news_article(article)
        assert result is not None
        assert result["title"] == "No title"
        assert result["summary"] == ""

    def test_process_news_article_invalid_type(self):
        """Test processing non-dict article."""
        assert _process_news_article(None) is None
        assert _process_news_article("string") is None
        assert _process_news_article([]) is None
