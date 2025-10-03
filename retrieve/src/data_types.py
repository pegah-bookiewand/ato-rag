from dataclasses import dataclass
from typing import List, Optional

@dataclass
class RetrieveRequest:
    query: str
    top_k: Optional[int] = 5
    top_k_multiplier: Optional[int] = 10

@dataclass
class KGNode:
    id: str
    text: str
    page: int
    type: str
    document_id: str
    order: int
    score: Optional[float] = None

@dataclass
class ResultMetadata:
    parent: KGNode
    descendant: List[KGNode]
    retrieved_descendant: List[KGNode]
    retrieved_score: List[float]
    document: str
    document_path: str
    sub_category: str
    category: str

@dataclass
class Result:
    text: str
    metadata: ResultMetadata

@dataclass
class RetrieveResponse:
    query: str
    results: List[Result]
