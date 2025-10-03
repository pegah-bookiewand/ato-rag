from fastapi import FastAPI, HTTPException, APIRouter
from contextlib import asynccontextmanager

from utils.initialization import get_neo4j_driver, get_embedding_client
from data_types import RetrieveRequest, RetrieveResponse
from retrieve_functions import retrieve_text, enrich_retrieved_text
from common.logs import get_logger

logger = get_logger()

neo4j_driver = get_neo4j_driver()
embedding_client, embedding_model_name = get_embedding_client()


# Use lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Custom lifespan event handler for FastAPI startup and shutdown events.
    """
    # Startup event
    if not neo4j_driver:
        raise RuntimeError("Neo4j driver failed to initialize.")
    if not embedding_client:
        raise RuntimeError("Embedding model configuration is incomplete.")

    yield  # Proceed to application

    # Shutdown event
    if neo4j_driver:
        neo4j_driver.close()

router = APIRouter()

# Initialize FastAPI with the lifespan handler
app = FastAPI(lifespan=lifespan)
app.include_router(router)


@router.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest):
    """
    Retrieves documents based on the query.

    Args:
        request (RetrieveRequest): Contains the query and top_k parameter.

    Returns:
        RetrieveResponse: A list of retrieved documents.
    """
    # Validate query length
    if not request.query or len(request.query.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        # Perform retrieval
        initial_retrieve_results = retrieve_text(
            query=request.query,
            top_k=request.top_k,
            top_k_multiplier=request.top_k_multiplier,
            neo4j_driver=neo4j_driver,
            embedding_client=embedding_client,
            embedding_model_name=embedding_model_name,
            logger=logger
        )
        retrieve_response = enrich_retrieved_text(retrieved_response=initial_retrieve_results,
                                                  top_k=request.top_k,
                                                  neo4j_driver=neo4j_driver,
                                                  logger=logger)
        return retrieve_response
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
