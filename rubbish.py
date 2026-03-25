def llm_rerank_batch(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    if not documents:
        return []
    doc_list_str = "\n".join(
        [f"{doc.get('id', '')} - {doc.get('title', '')} - {doc.get('document', '')}" for i,
         doc in enumerate(documents)]
    )
    # print(doc_list_str)

    prompt = f"""Rank the movies listed below by relevance to the following search query.

              Query: "{query}"

              Movies:
              {doc_list_str}

              Return ONLY the movie IDs in order of relevance (best match first). Return a valid JSON list, nothing else.

              For example:
              [75, 12, 34, 2, 1]

              Ranking:"""
    scored_docs = []
    response = client.models.generate_content(model=model, contents=prompt)
    ranking_text = (response.text or "").strip()
    ranking = json.loads(ranking_text)
    print(ranking)
    for doc in documents:
        scored_docs.append({**doc, "batch_rank": ranking.index(doc["id"]) + 1})
    scored_docs.sort(key=lambda x: x["batch_rank"], reverse=True)
    return scored_docs[:limit]
