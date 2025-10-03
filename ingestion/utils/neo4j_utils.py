import time
import uuid
from typing import Dict, Any, List
import networkx as nx

from neo4j import Driver, Query
from neo4j.exceptions import CypherSyntaxError, SessionExpired


def delete_existing_graph(neo4j_driver: Driver, logger: Any) -> None:
    """
    Delete all nodes and relationships in the graph.

    Parameters
    ----------
    neo4j_driver : Driver
        The Neo4j driver instance used to connect to the database.
    logger

    Returns
    -------
    None
    """
    with neo4j_driver.session() as session:
        # Delete all nodes and relationships in the graph
        session.run("MATCH (n) DETACH DELETE n")
        logger.info("Existing graph in Neo4j has been deleted.")


def add_knowledge_graph_to_neo4j(
        kg: nx.Graph,
        neo4j_driver: Driver,
        logger: Any,
        database_name: str = "neo4j",
        batch_size: int = 20_000,
) -> Dict:
    """
    Efficiently imports a NetworkX graph into Neo4j using batch processing and optimized Cypher queries.

    Args:
        kg: NetworkX graph with UUID nodes and edges
        neo4j_driver: Neo4j driver instance
        logger: Any
        database_name: Name of the Neo4j database
        batch_size: int (default=20_000)

    Returns:
        Dict with timing statistics
    """
    logger.info("Ingesting the NetworkX KG into Neo4j...")
    start_time = time.time()
    stats = {}

    def create_node_batch_query():
        # Using UNWIND for better performance with batches
        return """
        UNWIND $nodes AS node
        MERGE (n:${label} {id: node.id})
        SET n = node.properties
        RETURN count(*)
        """

    def create_relationship_batch_query():
        return """
        UNWIND $relationships AS rel
        MATCH (source {id: rel.source})
        MATCH (target {id: rel.target})
        MERGE (source)-[r:`${rel_type}` {id: rel.id}]->(target)
        RETURN count(*)
        """

    # Process nodes
    node_creation_start = time.time()

    with neo4j_driver.session(database=database_name) as session:

        # Group nodes by label for batch processing
        nodes_by_label = {}
        for node_id in kg.nodes():
            node_data = kg.nodes[node_id]
            label = node_data.get('label', 'Node')
            if label not in nodes_by_label:
                nodes_by_label[label] = []

            properties = {k: v for k, v in node_data.items() if k != 'label'}
            properties['id'] = str(node_id)
            properties['type'] = label

            nodes_by_label[label].append({
                'id': str(node_id),
                'properties': properties
            })

        # Process nodes by label in batches
        for label, nodes in nodes_by_label.items():
            query = create_node_batch_query().replace('${label}', label)

            for i in range(0, len(nodes), batch_size):
                batch = nodes[i:i + batch_size]

                try:
                    s = time.time()
                    session.execute_write(
                        lambda tx: tx.run(query, nodes=batch)
                    )
                    e = time.time()
                    logger.info(f'{len(batch)} {label} nodes added: {(e - s):.1f}')
                except Exception as e:
                    logger.info(f"Error processing node batch: {e}")
                    continue

    node_creation_time = time.time() - node_creation_start
    stats['node_creation_time'] = node_creation_time

    # Process relationships
    rel_creation_start = time.time()

    with neo4j_driver.session(database=database_name) as session:
        # Group relationships by type for batch processing
        rels_by_type = {}
        for source, target, edge_data in kg.edges(data=True):
            rel_type = edge_data.get('relationship_type', 'RELATED_TO')
            if rel_type not in rels_by_type:
                rels_by_type[rel_type] = []

            rel_data = {
                'id': str(edge_data.get('id', uuid.uuid4())),
                'source': str(source),
                'target': str(target)
            }
            rels_by_type[rel_type].append(rel_data)

        # Process relationships by type in batches
        for rel_type, rels in rels_by_type.items():
            query = create_relationship_batch_query().replace('${rel_type}', rel_type)

            for i in range(0, len(rels), batch_size):
                batch = rels[i:i + batch_size]
                try:
                    s = time.time()
                    session.execute_write(
                        lambda tx: tx.run(query, relationships=batch)
                    )
                    e = time.time()
                    logger.info(f'{len(batch)} {rel_type} edges added: {(e - s):.1f}')
                except Exception as e:
                    logger.info(f"Error processing relationship batch: {e}")
                    continue

    rel_creation_time = time.time() - rel_creation_start
    stats['relationship_creation_time'] = rel_creation_time

    total_time = time.time() - start_time
    stats['total_time'] = total_time

    logger.info(f"""
        Import Statistics:
        -----------------
        Nodes Creation Time: {node_creation_time:.2f} seconds
        Relationships Creation Time: {rel_creation_time:.2f} seconds
        Total Time: {total_time:.2f} seconds
        Nodes Processed: {kg.number_of_nodes()}
        Relationships Processed: {kg.number_of_edges()}
    """)
    logger.info("Ingestion to Neo4j is completed.")
    return stats


def execute_query(
        query: str,
        neo4j_driver,
        logger,
        params: dict = {},
        database_name: str = "neo4j",
        retry_on_session_expired: bool = True
) -> List[Dict[str, Any]]:
    """Query Neo4j database.

    Args:
        query (str): The Cypher query to execute.
        neo4j_driver
        logger
        params (dict): The parameters to pass to the query.
        database_name
        retry_on_session_expired

    Returns:
        List[Dict[str, Any]]: The list of dictionaries containing the query results.
    """
    with neo4j_driver.session(database=database_name) as session:
        try:
            print("query", query)
            data = session.run(Query(text=query), params)
            json_data = [r.data() for r in data]
            logger.info(f"Query executed successfully: {query}")
            return json_data
        except CypherSyntaxError as e:
            raise ValueError(f"Generated Cypher Statement is not valid\n{e}")
        except (
                SessionExpired
        ) as e:  # Session expired is a transient error that can be retried
            if retry_on_session_expired:
                return execute_query(
                    query,
                    neo4j_driver,
                    logger,
                    params=params,
                    retry_on_session_expired=False
                )
            else:
                raise e