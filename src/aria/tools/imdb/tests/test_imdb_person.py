"""Tests for IMDB person details and filmography functions.

Extracted from ``test_imdb_functions`` with no behavioral changes.
"""

from unittest.mock import MagicMock, patch

from aria.tools.imdb.constants import ERROR_EMPTY_IMDB_ID
from aria.tools.imdb.functions import (
    get_person_details,
    get_person_filmography,
)
from aria.tools.imdb.tests._imdb_helpers import (
    _response_data,
    _response_error,
)


class TestGetPersonDetails:
    """Tests for get_person_details function."""

    @patch("aria.tools.imdb.functions.get_name")
    def test_get_person_success(self, mock_get_name):
        """Test successful person details retrieval."""
        mock_person = MagicMock()
        mock_person.imdbId = "nm0000206"
        mock_person.name = "Keanu Reeves"
        mock_person.bio = "Keanu Charles Reeves is a Canadian actor."
        mock_person.image_url = "https://example.com/keanu.jpg"
        mock_person.birth_date = "1964-09-02"
        mock_person.birth_place = "Beirut, Lebanon"
        mock_person.death_date = None
        mock_person.death_place = None
        mock_person.knownfor = ["The Matrix", "John Wick", "Speed"]
        mock_person.primary_profession = ["actor", "producer"]
        mock_person.height = "6' 1\" (1.86 m)"
        mock_get_name.return_value = mock_person

        result = _response_data(get_person_details("Get person", "nm0000206"))
        assert result["imdb_id"] == "nm0000206"
        assert result["name"] == "Keanu Reeves"
        assert result["birth_place"] == "Beirut, Lebanon"

    def test_get_person_empty_id(self):
        """Test get person with empty ID returns error."""
        err = _response_error(get_person_details("Get person", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_name")
    def test_get_person_not_found(self, mock_get_name):
        """Test get person when not found."""
        mock_get_name.return_value = None
        err = _response_error(get_person_details("Get person", "nm9999999"))
        assert "No person found" in err


class TestGetPersonFilmography:
    """Tests for get_person_filmography function."""

    @patch("aria.tools.imdb.functions.get_filmography")
    def test_get_filmography_success(self, mock_get_filmography):
        """Test successful filmography retrieval."""
        mock_credit = MagicMock()
        mock_credit.imdbId = "tt15398776"
        mock_credit.title = "Oppenheimer"
        mock_credit.year = 2023
        mock_credit.kind = "movie"
        mock_credit.rating = 8.2

        mock_get_filmography.return_value = {"director": [mock_credit]}

        result = _response_data(get_person_filmography("Get filmography", "nm0634240"))
        assert "filmography" in result
        assert "director" in result["filmography"]
        assert result["filmography"]["director"][0]["title"] == "Oppenheimer"

    def test_get_filmography_empty_id(self):
        """Test get filmography with empty ID returns error."""
        err = _response_error(get_person_filmography("Get filmography", ""))
        assert err == ERROR_EMPTY_IMDB_ID

    @patch("aria.tools.imdb.functions.get_filmography")
    def test_get_filmography_not_found(self, mock_get_filmography):
        """Test get filmography when not found."""
        mock_get_filmography.return_value = None
        err = _response_error(get_person_filmography("Get filmography", "nm9999999"))
        assert "No filmography found" in err
