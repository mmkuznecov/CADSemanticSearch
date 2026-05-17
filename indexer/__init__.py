"""FAISS-backed search index. Typical usage:

from indexer import CADIndex, IndexBuilder

index = CADIndex(Path("data/index"), Path("data/catalogue.db"))
index.load_all()
results = index.search("yarotsky", query_vec, k=20)
"""

from .faiss_index import CADIndex, IndexBuilder, SearchResult

__all__ = ["CADIndex", "IndexBuilder", "SearchResult"]
