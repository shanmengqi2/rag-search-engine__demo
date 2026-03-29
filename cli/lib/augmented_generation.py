import os

from dotenv import load_dotenv
from .search_utils import (
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    SEARCH_MULTIPLIER,
    load_movies,
)

MODEL = "gemma-3-27b-it"


def _get_genai_client():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")

    from google import genai

    return genai.Client(api_key=api_key)


def _build_hybrid_search():
    from .hybrid_search import HybridSearch

    movies = load_movies()
    return HybridSearch(movies)


def generate_answer(search_results, query, limit=5):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""You are a RAG agent for Hoopla, a movie streaming service.
    Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
    Provide a comprehensive answer that addresses the user's query.

    Query: {query}

    Documents:
    {context}

    Answer:"""

    client = _get_genai_client()
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip()


def rag(query, limit=DEFAULT_SEARCH_LIMIT):
    hybrid_search = _build_hybrid_search()

    search_results = hybrid_search.rrf_search(
        query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER
    )

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }

    answer = generate_answer(search_results, query, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "answer": answer,
    }


def rag_command(query):
    return rag(query)


def summarize_command(query, limit=DEFAULT_SEARCH_LIMIT):
    hybrid_search = _build_hybrid_search()

    search_results = hybrid_search.rrf_search(
        query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER
    )

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }

    summarize_result = summarize(search_results, query, limit)
    return {
        "query": query,
        "search_results": search_results[:limit],
        "summary": summarize_result,
    }


def summarize(search_results, query, limit=DEFAULT_SEARCH_LIMIT):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

    The goal is to provide comprehensive information so that users know what their options are.
    Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

    This should be tailored to Hoopla users. Hoopla is a movie streaming service.

    Query: {query}

    Search results:
    {context}

    Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

    client = _get_genai_client()
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip()

def citations_command(query, limit=DEFAULT_SEARCH_LIMIT):
    hybrid_search = _build_hybrid_search()

    search_results = hybrid_search.rrf_search(
        query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER
    )

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    citations_result = citations(search_results, query, limit)
    return {
        "query": query,
        "search_results": search_results[:limit],
        "citations": citations_result,
    }

def citations(search_results, query, limit=DEFAULT_SEARCH_LIMIT):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"
    
    prompt = prompt = f"""Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Hoopla, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{context}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""
    
    client = _get_genai_client()
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip()

def question_command(query, limit=DEFAULT_SEARCH_LIMIT):
    hybrid_search = _build_hybrid_search()

    search_results = hybrid_search.rrf_search(
        query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER
    )

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }

    question_result = question(search_results, query, limit)
    return {
        "query": query,
        "search_results": search_results[:limit],
        "question": question_result,
    }

def question(search_results, question_text, limit=DEFAULT_SEARCH_LIMIT):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"
    
    prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla, a streaming service.

Question: {question_text}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""
    
    client = _get_genai_client()
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip()
