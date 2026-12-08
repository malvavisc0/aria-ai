"""Tests for IMDB tool functions.

This module tests the IMDB tool functions with mocked API responses
to avoid making real API calls during testing.
"""

from unittest.mock import MagicMock, patch

from aria.tools.imdb.constants import ERROR_EMPTY_IMDB_ID
from aria.tools.imdb.functions import (
    get_all_series_episodes,
    get_movie_details,
    get_movie_reviews,
    get_movie_trivia,
)
from aria.tools.imdb.tests._imdb_helpers import (
    _response_data,
    _response_error,
)


class TestGetMovieDetails:
    """Tests for get_movie_details function."""

    @patch("aria.tools.imdb.functions.get_movie")
    def test_get_details_success(self, mock_get_movie):
        """Test successful movie details retrieval."""
        mock_movie = MagicMock()
        mock_movie.imdbId = "tt0133093"
        mock_movie.title = "The Matrix"
        mock_movie.year = 1999
        mock_movie.kind = "movie"
        mock_movie.duration = 136.0
        mock_movie.rating = 8.7
        mock_movie.votes = 2230088
        mock_movie.metacritic_rating = 73
        mock_movie.mpaa = "R"
        mock_movie.plot = "A computer hacker learns about the Matrix"
        mock_movie.genres = ["Action", "Sci-Fi"]
        mock_movie.languages_text = ["English"]
        mock_movie.countries = ["United States", "Australia"]
        mock_movie.directors = []
        mock_movie.stars = []
        mock_movie.categories = {}
        mock_movie.release_date = "1999-03-31"
        mock_movie.cover_url = "https://example.com/cover.jpg"
        mock_movie.worldwide_gross = "463517383 USD"
        mock_movie.production_budget = "63000000 USD"
        mock_movie.awards = MagicMock()
        mock_movie.awards.wins = 42
        mock_movie.awards.nominations = 52
        mock_movie.awards.prestigious_award = None
        mock_get_movie.return_value = mock_movie

        result = _response_data(get_movie_details("Get details", "tt0133093"))
        assert result["imdb_id"] == "tt0133093"
        assert result["title"] == "The Matrix"
        assert result["year"] == 1999
        assert result["awards"]["wins"] == 42
        assert result["writers"] == []
        assert result["producers"] == []
        assert result["cast"] == []

    @patch("aria.tools.imdb.functions.get_movie")
    def test_get_details_with_writers_and_cast(self, mock_get_movie):
        """Test details with writers, producers, and cast from categories."""
        mock_movie = MagicMock()
        mock_movie.imdbId = "tt0133093"
        mock_movie.title = "The Matrix"
        mock_movie.year = 1999
        mock_movie.kind = "movie"
        mock_movie.duration = 136.0
        mock_movie.rating = 8.7
        mock_movie.votes = 2230088
        mock_movie.metacritic_rating = 73
        mock_movie.mpaa = "R"
        mock_movie.plot = "A computer hacker learns about the Matrix"
        mock_movie.genres = ["Action", "Sci-Fi"]
        mock_movie.languages_text = ["English"]
        mock_movie.countries = ["United States", "Australia"]
        mock_movie.directors = []
        mock_movie.stars = []
        mock_movie.release_date = "1999-03-31"
        mock_movie.cover_url = "https://example.com/cover.jpg"
        mock_movie.worldwide_gross = "463517383 USD"
        mock_movie.production_budget = "63000000 USD"
        mock_movie.awards = None

        # Set up categories with writers, producers, and cast
        mock_writer = MagicMock()
        mock_writer.imdbId = "nm0905152"
        mock_writer.name = "Lilly Wachowski"

        mock_producer = MagicMock()
        mock_producer.imdbId = "nm0905154"
        mock_producer.name = "Joel Silver"

        mock_cast_member = MagicMock()
        mock_cast_member.imdbId = "nm0000206"
        mock_cast_member.name = "Keanu Reeves"
        mock_cast_member.characters = ["Neo"]

        mock_movie.categories = {
            "writer": [mock_writer],
            "producer": [mock_producer],
            "cast": [mock_cast_member],
        }
        mock_get_movie.return_value = mock_movie

        result = _response_data(get_movie_details("Get details", "tt0133093"))
        assert len(result["writers"]) == 1
        assert result["writers"][0]["name"] == "Lilly Wachowski"
        assert result["writers"][0]["imdb_id"] == "nm0905152"
        assert len(result["producers"]) == 1
        assert result["producers"][0]["name"] == "Joel Silver"
        assert len(result["cast"]) == 1
        assert result["cast"][0]["name"] == "Keanu Reeves"
        assert result["cast"][0]["characters"] == ["Neo"]

    @patch("aria.tools.imdb.functions.get_movie")
    def test_get_details_director_fallback_from_categories(self, mock_get_movie):
        """Test directors fall back to categories when direct list is empty."""
        mock_movie = MagicMock()
        mock_movie.imdbId = "tt0133093"
        mock_movie.title = "The Matrix"
        mock_movie.year = 1999
        mock_movie.kind = "movie"
        mock_movie.duration = 136.0
        mock_movie.rating = 8.7
        mock_movie.votes = 2230088
        mock_movie.metacritic_rating = 73
        mock_movie.mpaa = "R"
        mock_movie.plot = "A computer hacker learns about the Matrix"
        mock_movie.genres = ["Action", "Sci-Fi"]
        mock_movie.languages_text = ["English"]
        mock_movie.countries = ["United States", "Australia"]
        mock_movie.directors = []  # Empty directors
        mock_movie.stars = []
        mock_movie.release_date = "1999-03-31"
        mock_movie.cover_url = None
        mock_movie.worldwide_gross = None
        mock_movie.production_budget = None
        mock_movie.awards = None

        # Director available in categories as fallback
        mock_cat_director = MagicMock()
        mock_cat_director.imdbId = "nm0905152"
        mock_cat_director.name = "Lana Wachowski"

        mock_movie.categories = {
            "director": [mock_cat_director],
            "writer": [],
            "producer": [],
            "cast": [],
        }
        mock_get_movie.return_value = mock_movie

        result = _response_data(get_movie_details("Get details", "tt0133093"))
        assert len(result["directors"]) == 1
        assert result["directors"][0]["name"] == "Lana Wachowski"

    def test_get_details_empty_id(self):
        """Test get details with empty ID returns error."""
        err = _response_error(get_movie_details("Get details", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_movie")
    def test_get_details_not_found(self, mock_get_movie):
        """Test get details when movie not found."""
        mock_get_movie.return_value = None
        err = _response_error(get_movie_details("Get details", "tt9999999"))
        assert "No movie/series found" in err

    @patch("aria.tools.imdb.functions.get_movie")
    def test_get_details_exception(self, mock_get_movie):
        """Test get details handling exceptions."""
        mock_get_movie.side_effect = Exception("Network error")
        err = _response_error(get_movie_details("Get details", "tt0133093"))
        assert err


class TestGetAllSeriesEpisodes:
    """Tests for get_all_series_episodes function."""

    @patch("aria.tools.imdb.functions.get_all_episodes")
    def test_get_episodes_success(self, mock_get_episodes):
        """Test successful episodes retrieval."""
        mock_episode = MagicMock()
        mock_episode.imdbId = "tt0959621"
        mock_episode.title = "Pilot"
        mock_episode.year = 2008
        mock_episode.rating = 9.0
        mock_episode.votes = 76202
        mock_episode.plot = "Walter White is diagnosed with cancer."
        mock_episode.release_date = "2008-01-20"
        mock_episode.duration = 3480
        mock_episode.genres = ["Crime", "Drama"]

        mock_get_episodes.return_value = [mock_episode]

        result = _response_data(get_all_series_episodes("Get episodes", "tt0903747"))
        assert "episodes" in result
        assert result["episode_count"] == 1
        assert result["episodes"][0]["title"] == "Pilot"

    def test_get_episodes_empty_id(self):
        """Test get episodes with empty ID returns error."""
        err = _response_error(get_all_series_episodes("Get episodes", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_all_episodes")
    def test_get_episodes_not_found(self, mock_get_episodes):
        """Test get episodes when not found."""
        mock_get_episodes.return_value = None
        err = _response_error(get_all_series_episodes("Get episodes", "tt9999999"))
        assert "No episodes found" in err

    @patch("aria.tools.imdb.functions.get_all_episodes")
    def test_get_episodes_empty_list(self, mock_get_episodes):
        """Test get episodes with empty list."""
        mock_get_episodes.return_value = []
        err = _response_error(get_all_series_episodes("Get episodes", "tt9999999"))
        assert "No episodes found" in err


class TestGetMovieReviews:
    """Tests for get_movie_reviews function."""

    @patch("aria.tools.imdb.functions.get_reviews")
    def test_get_reviews_success(self, mock_get_reviews):
        """Test successful reviews retrieval."""
        mock_review = {
            "spoiler": False,
            "summary": "Great movie!",
            "text": "This is an amazing film.",
            "authorRating": 10,
            "upVotes": 100,
            "downVotes": 5,
        }
        mock_get_reviews.return_value = [mock_review]

        result = _response_data(get_movie_reviews("Get reviews", "tt0133093"))
        assert "reviews" in result
        assert result["review_count"] == 1
        assert result["reviews"][0]["summary"] == "Great movie!"

    def test_get_reviews_empty_id(self):
        """Test get reviews with empty ID returns error."""
        err = _response_error(get_movie_reviews("Get reviews", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_reviews")
    def test_get_reviews_not_found(self, mock_get_reviews):
        """Test get reviews when not found."""
        mock_get_reviews.return_value = None
        err = _response_error(get_movie_reviews("Get reviews", "tt9999999"))
        assert "No reviews available" in err


class TestGetMovieTrivia:
    """Tests for get_movie_trivia function."""

    @patch("aria.tools.imdb.functions.get_trivia")
    def test_get_trivia_success(self, mock_get_trivia):
        """Test successful trivia retrieval."""
        mock_trivia = {
            "body": "The movie cost only $8 million to make.",
            "interestScore": {"usersVoted": 1929, "usersInterested": 1903},
        }
        mock_get_trivia.return_value = [mock_trivia]

        result = _response_data(get_movie_trivia("Get trivia", "tt0110912"))
        assert "trivia" in result
        assert result["trivia_count"] == 1
        assert "8 million" in result["trivia"][0]["body"]

    def test_get_trivia_empty_id(self):
        """Test get trivia with empty ID returns error."""
        err = _response_error(get_movie_trivia("Get trivia", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_trivia")
    def test_get_trivia_not_found(self, mock_get_trivia):
        """Test get trivia when not found."""
        mock_get_trivia.return_value = None
        err = _response_error(get_movie_trivia("Get trivia", "tt9999999"))
        assert "No trivia available" in err


class TestReasonParameter:
    """Tests that reason parameter is accepted and does not affect output."""

    @patch("aria.tools.imdb.functions.get_movie")
    def test_reason_in_get_details(self, mock_get_movie):
        """Test reason parameter in get_movie_details."""
        mock_movie = MagicMock()
        mock_movie.imdbId = "tt0133093"
        mock_movie.title = "Test"
        mock_movie.year = 2000
        mock_movie.kind = "movie"
        mock_movie.duration = 120
        mock_movie.rating = 7.0
        mock_movie.votes = 1000
        mock_movie.metacritic_rating = 70
        mock_movie.mpaa = "R"
        mock_movie.plot = "Test plot"
        mock_movie.genres = []
        mock_movie.languages_text = []
        mock_movie.countries = []
        mock_movie.directors = []
        mock_movie.stars = []
        mock_movie.categories = {}
        mock_movie.release_date = "2000-01-01"
        mock_movie.cover_url = None
        mock_movie.worldwide_gross = None
        mock_movie.production_budget = None
        mock_movie.awards = None
        mock_get_movie.return_value = mock_movie

        result = _response_data(get_movie_details("My reason here", "tt0133093"))
        assert result["imdb_id"] == "tt0133093"
