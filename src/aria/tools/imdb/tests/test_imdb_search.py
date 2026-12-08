"""Tests for IMDB title-type/error helpers and search.

Extracted from ``test_imdb_functions`` with no behavioral changes.
"""

from unittest.mock import MagicMock, patch

import pytest

from aria.tools.imdb.constants import (
    ERROR_EMPTY_QUERY,
    ERROR_INVALID_TITLE_TYPE,
    ERROR_NETWORK,
    ERROR_RATE_LIMIT,
    ERROR_TIMEOUT,
)
from aria.tools.imdb.functions import (
    _classify_error,
    _get_title_type,
    search_imdb_titles,
)
from aria.tools.imdb.tests._imdb_helpers import (
    _response_data,
    _response_error,
)


class TestGetTitleType:
    """Tests for _get_title_type helper function."""

    def test_none_returns_none(self):
        """Test that None input returns None."""
        result = _get_title_type(None)
        assert result is None

    def test_movie_type(self):
        """Test 'movie' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("movie")
        assert result == TitleType.Movies

    def test_movies_alias(self):
        """Test 'movies' alias returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("movies")
        assert result == TitleType.Movies

    def test_series_type(self):
        """Test 'series' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("series")
        assert result == TitleType.Series

    def test_tv_alias(self):
        """Test 'tv' alias returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("tv")
        assert result == TitleType.Series

    def test_episode_type(self):
        """Test 'episode' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("episode")
        assert result == TitleType.Episodes

    def test_short_type(self):
        """Test 'short' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("short")
        assert result == TitleType.Shorts

    def test_tv_movie_type(self):
        """Test 'tv_movie' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("tv_movie")
        assert result == TitleType.TvMovie

    def test_video_type(self):
        """Test 'video' returns correct enum."""
        from imdbinfo import TitleType

        result = _get_title_type("video")
        assert result == TitleType.Video

    def test_case_insensitive(self):
        """Test that type matching is case-insensitive."""
        from imdbinfo import TitleType

        result = _get_title_type("MOVIE")
        assert result == TitleType.Movies

    def test_whitespace_stripped(self):
        """Test that whitespace is stripped from input."""
        from imdbinfo import TitleType

        result = _get_title_type("  movie  ")
        assert result == TitleType.Movies

    def test_invalid_type_raises_error(self):
        """Test that invalid type raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            _get_title_type("invalid_type")
        assert ERROR_INVALID_TITLE_TYPE.split("{")[0] in str(exc_info.value)


class TestClassifyError:
    """Tests for _classify_error helper function."""

    def test_connection_error(self):
        """Test classification of connection errors."""
        error = Exception("Connection refused")
        result = _classify_error(error)
        assert result == ERROR_NETWORK

    def test_network_error(self):
        """Test classification of network errors."""
        error = Exception("Network unreachable")
        result = _classify_error(error)
        assert result == ERROR_NETWORK

    def test_dns_error(self):
        """Test classification of DNS errors."""
        error = Exception("DNS resolve failed")
        result = _classify_error(error)
        assert result == ERROR_NETWORK

    def test_timeout_error(self):
        """Test classification of timeout errors."""
        error = Exception("Request timed out")
        result = _classify_error(error)
        assert result == ERROR_TIMEOUT

    def test_rate_limit_error(self):
        """Test classification of rate limit errors."""
        error = Exception("Rate limit exceeded (429)")
        result = _classify_error(error)
        assert result == ERROR_RATE_LIMIT

    def test_unknown_error(self):
        """Test classification of unknown errors."""
        error = Exception("Something unexpected")
        result = _classify_error(error)
        assert "Something unexpected" in result


class TestSearchImdbTitles:
    """Tests for search_imdb_titles function."""

    @patch("aria.tools.imdb.functions.search_title")
    def test_search_success(self, mock_search):
        """Test successful title search."""
        mock_result = MagicMock()
        mock_title = MagicMock()
        mock_title.imdbId = "tt0133093"
        mock_title.title = "The Matrix"
        mock_title.year = 1999
        mock_title.kind = "movie"
        mock_title.rating = 8.7
        mock_result.titles = [mock_title]
        mock_result.names = []
        mock_search.return_value = mock_result

        result = _response_data(search_imdb_titles("Search for Matrix", "Matrix"))
        assert "titles" in result
        assert len(result["titles"]) == 1
        assert result["titles"][0]["imdb_id"] == "tt0133093"
        assert result["titles"][0]["title"] == "The Matrix"

    @patch("aria.tools.imdb.functions.search_title")
    def test_search_with_names(self, mock_search):
        """Test search returning both titles and names."""
        mock_result = MagicMock()
        mock_title = MagicMock()
        mock_title.imdbId = "tt0133093"
        mock_title.title = "The Matrix"
        mock_title.year = 1999
        mock_title.kind = "movie"
        mock_title.rating = 8.7
        mock_name = MagicMock()
        mock_name.imdbId = "nm0000206"
        mock_name.name = "Keanu Reeves"
        mock_name.job = "actor"
        mock_result.titles = [mock_title]
        mock_result.names = [mock_name]
        mock_search.return_value = mock_result

        result = _response_data(search_imdb_titles("Search", "Matrix"))
        assert len(result["titles"]) == 1
        assert len(result["names"]) == 1
        assert result["names"][0]["name"] == "Keanu Reeves"

    def test_search_empty_query(self):
        """Test search with empty query returns error."""
        err = _response_error(search_imdb_titles("Search", ""))
        assert err == ERROR_EMPTY_QUERY

    def test_search_whitespace_query(self):
        """Test search with whitespace-only query returns error."""
        err = _response_error(search_imdb_titles("Search", "   "))
        assert err == ERROR_EMPTY_QUERY

    @patch("aria.tools.imdb.functions.search_title")
    def test_search_no_results(self, mock_search):
        """Test search with no results."""
        mock_result = MagicMock()
        mock_result.titles = []
        mock_result.names = []
        mock_search.return_value = mock_result

        err = _response_error(search_imdb_titles("Search", "nonexistent"))
        assert "No results found" in err

    @patch("aria.tools.imdb.functions.search_title")
    def test_search_with_title_type_filter(self, mock_search):
        """Test search with title type filter."""
        from imdbinfo import TitleType

        mock_result = MagicMock()
        mock_result.titles = []
        mock_result.names = []
        mock_search.return_value = mock_result

        search_imdb_titles("Search", "Matrix", title_type="movie")
        mock_search.assert_called_once_with("Matrix", title_type=TitleType.Movies)

    @patch("aria.tools.imdb.functions.search_title")
    def test_search_exception(self, mock_search):
        """Test search handling exceptions."""
        mock_search.side_effect = Exception("Network error")
        err = _response_error(search_imdb_titles("Search", "Matrix"))
        assert err
