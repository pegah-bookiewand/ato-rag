import os
from typing import Tuple, List, Any
import hashlib

from dotenv import load_dotenv
import numpy as np


from ingestion.utils.neo4j_utils import execute_query
from ingestion.utils.embedding import get_embedding, get_batch_loader

load_dotenv()


def filter_precomputed_embeddings(
        batch: List[Tuple],
        embedding_dir: str,
        logger: Any
):
    not_precomputed_batch = []
    precomputed_embeddings = {}
    for idx, node in enumerate(batch):
        node_id, node_category, node_sub_category, node_document, node_page, node_order, node_text = node
        hash_str = f"{node_category}/{node_sub_category}/{node_document}/{node_page}/{node_order}/{node_text}"
        hash_value = hashlib.sha256(hash_str.encode()).hexdigest()

        path = os.path.join(embedding_dir, f"{hash_value}.npz")
        if os.path.isfile(path):
            logger.info(f"Embeddings of the node with id {node_id} and text '{node_text}' is computed already.")
            node_embedding = np.load(path)["embedding"].tolist()
            precomputed_embeddings[node_id] = node_embedding
        else:
            not_precomputed_batch.append(
                (node_id, node_category, node_sub_category, node_document, node_page, node_order, node_text)
            )
    return not_precomputed_batch, precomputed_embeddings


def generate_embeddings(
        neo4j_driver,
        embedding_client,
        embedding_model_name,
        embedding_dir: str,
        logger
):
    logger.info("Starting generate_embeddings function...")
    logger.info(f"Using embedding directory: {embedding_dir}")
    logger.info(f"Using embedding model: {embedding_model_name}")

    # Log the query we're about to execute
    get_text_nodes_query = """
    MATCH (n:Text) 
    WHERE n.text IS NOT NULL
    
    MATCH (doc:Document) 
    WHERE doc.id = n.document_id
    
    OPTIONAL MATCH (doc)-[:IS_DOCUMENT_OF]->(subCat:SubCategory)
    OPTIONAL MATCH (subCat)-[:IS_SUB_CATEGORY_OF]->(cat:Category)
    
    RETURN 
        n.text AS text,
        n.id AS id,
        n.page AS page,
        n.order AS order,
        doc.text AS document,
        subCat.text AS sub_category,
        cat.text AS category        
    """
    logger.info("Executing Neo4j query to fetch text nodes...")

    try:
        node_list_results = execute_query(query=get_text_nodes_query,
                                        neo4j_driver=neo4j_driver,
                                        logger=logger)
        logger.info(f"Successfully fetched {len(node_list_results)} Text nodes.")
    except Exception as e:
        logger.error(f"Failed to execute Neo4j query: {str(e)}")
        raise

    try:
        logger.info("Initializing batch loader...")
        batch_loader = get_batch_loader(node_list=node_list_results, embedding_model_name=embedding_model_name)
        logger.info("Batch loader initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize batch loader: {str(e)}")
        raise

    embeddings = {}
    logger.info("Starting batch processing...")
    
    for batch_idx, batch in enumerate(batch_loader):
        logger.info(f"Processing batch {batch_idx + 1} with {len(batch)} texts...")

        try:
            # check if embeddings exists in local storage
            logger.info("Checking for precomputed embeddings...")
            batch, precomputed_batch_embeddings = filter_precomputed_embeddings(
                batch=batch,
                embedding_dir=embedding_dir,
                logger=logger
            )
            logger.info(f"Found {len(precomputed_batch_embeddings)} precomputed embeddings")
            logger.info(f"Need to compute {len(batch)} new embeddings")

            if len(batch) != 0:
                batch_node_id = [b[0] for b in batch]
                batch_node_text = [b[6] for b in batch]
                
                logger.info("Getting embeddings for new texts...")
                batch_embedding = get_embedding(
                    text=batch_node_text,
                    embedding_client=embedding_client,
                    embedding_model_name=embedding_model_name,
                )
                logger.info(f"Successfully generated {len(batch_embedding)} new embeddings")

                # saving batch_embedding into local storage
                logger.info("Saving new embeddings to local storage...")
                for idx, node in enumerate(batch):
                    node_id, node_category, node_sub_category, node_document, node_page, node_order, node_text = node
                    hash_str = f"{node_category}/{node_sub_category}/{node_document}/{node_page}/{node_order}/{node_text}"
                    hash_value = hashlib.sha256(hash_str.encode()).hexdigest()

                    path = os.path.join(embedding_dir, f"{hash_value}.npz")
                    np.savez(path, embedding=batch_embedding[idx])

                # extending embedding dict with batch_embedding
                for idx, node_id in enumerate(batch_node_id):
                    embeddings[node_id] = batch_embedding[idx]
                logger.info("Successfully saved new embeddings")

            # adding precomputed embeddings to the embeddings dict
            for node_id, node_embedding in precomputed_batch_embeddings.items():
                embeddings[node_id] = node_embedding

        except Exception as e:
            logger.error(f"Error processing batch {batch_idx + 1}: {str(e)}")
            raise

    logger.info("Starting to update Neo4j with embeddings...")
    for i, node in enumerate(node_list_results):
        try:
            node_text = node['text']
            node_id = node['id']
            node_embedding = embeddings[node_id]

            set_query = """
            MATCH (n)
            WHERE n.id = $id
            SET n.text_embedding = $embedding
            """
            logger.info(f"Updating node {i + 1}/{len(node_list_results)} (ID: {node_id})")
            logger.debug(f"Node text: {node_text[:100]}...")  # Log first 100 chars of text

            execute_query(query=set_query,
                        neo4j_driver=neo4j_driver,
                        logger=logger,
                        params={"id": node_id, "embedding": node_embedding})

        except Exception as e:
            logger.error(f"Error updating Neo4j for node {node_id}: {str(e)}")
            logger.error(f"Node details: text length={len(node_text)}, embedding length={len(node_embedding)}")
            raise

    logger.info("Generate embeddings completed successfully")
