"""Lazy target factories for the ax dispatcher."""


def _web_search():
    from aria.tools.search.webserp import web_search

    return web_search


def _academic_search():
    from aria.tools.search.academic import academic_search

    return academic_search


def _download():
    from aria.tools.search.download import download

    return download


def _visit_url():
    from aria.tools.browser.functions import visit_url

    return visit_url


def _browser_click():
    from aria.tools.browser.functions import browser_click

    return browser_click


def _research_run():
    from aria.tools.research.functions import research_run

    return research_run


def _research_schedule_add():
    from aria.tools.research.functions import research_schedule_add

    return research_schedule_add


def _research_schedule_list():
    from aria.tools.research.functions import research_schedule_list

    return research_schedule_list


def _research_schedule_remove():
    from aria.tools.research.functions import research_schedule_remove

    return research_schedule_remove


def _research_schedule_pause():
    from aria.tools.research.functions import research_schedule_pause

    return research_schedule_pause


def _research_schedule_resume():
    from aria.tools.research.functions import research_schedule_resume

    return research_schedule_resume


def _weather():
    from aria.tools.search.weather import get_current_weather

    return get_current_weather


def _youtube():
    from aria.tools.search.youtube import get_youtube_video_transcription

    return get_youtube_video_transcription


def _browser_close():
    from aria.tools.browser.functions import browser_close

    return browser_close


def _memory():
    from aria.tools.memory.functions import memory

    return memory


def _knowledge_status():
    from aria.tools.knowledge.functions import knowledge_status

    return knowledge_status


def _knowledge_search():
    from aria.tools.knowledge.functions import knowledge_search

    return knowledge_search


def _knowledge_reindex():
    from aria.tools.knowledge.functions import knowledge_reindex

    return knowledge_reindex


def _finance_stock():
    from aria.tools.search.finance import fetch_current_stock_price

    return fetch_current_stock_price


def _finance_company():
    from aria.tools.search.finance import fetch_company_information

    return fetch_company_information


def _finance_news():
    from aria.tools.search.finance import fetch_ticker_news

    return fetch_ticker_news


def _imdb_search():
    from aria.tools.imdb.functions import search_imdb_titles

    return search_imdb_titles


def _imdb_movie():
    from aria.tools.imdb.functions import get_movie_details

    return get_movie_details


def _imdb_person():
    from aria.tools.imdb.functions import get_person_details

    return get_person_details


def _imdb_filmography():
    from aria.tools.imdb.functions import get_person_filmography

    return get_person_filmography


def _imdb_episodes():
    from aria.tools.imdb.functions import get_all_series_episodes

    return get_all_series_episodes


def _imdb_reviews():
    from aria.tools.imdb.functions import get_movie_reviews

    return get_movie_reviews


def _imdb_trivia():
    from aria.tools.imdb.functions import get_movie_trivia

    return get_movie_trivia


def _http_request():
    from aria.tools.http.functions import http_request

    return http_request


def _python():
    from aria.tools.development.python import python

    return python


def _process():
    from aria.tools.process.functions import process

    return process


def _extras():
    from aria.cli.extras import get_venv_extras_json

    return get_venv_extras_json


def _documents_convert():
    from aria.tools.documents.functions import convert

    return convert


def _documents_extract():
    from aria.tools.documents.functions import extract

    return extract


def _documents_status():
    from aria.tools.documents.functions import status

    return status
