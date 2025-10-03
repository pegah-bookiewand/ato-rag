from typing import List, Dict, Union, Any

from neo4j import Driver
from openai import AzureOpenAI

from data_types import KGNode, ResultMetadata, Result, RetrieveResponse
from utils.embedding import get_embedding
from utils.neo4j_helpers import execute_query


def retrieve_text(
        query: str,
        top_k: int,
        top_k_multiplier: int,
        neo4j_driver: Driver,
        embedding_client: AzureOpenAI,
        embedding_model_name: str,
        logger: Any
) -> Dict[str, Union[str, List[KGNode]]]:
    query_embedding = get_embedding(
        text=query,
        embedding_client=embedding_client,
        embedding_model_name=embedding_model_name
    )
    neo4j_query = """
    CALL db.index.vector.queryNodes(
        'text_embedding', 
        $top_k, 
        $question_embedding
    ) YIELD node, score    
    RETURN 
        node,               
        score
    """
    top_k_augmented = top_k_multiplier * top_k
    retrieved = execute_query(
        neo4j_query,
        neo4j_driver,
        logger,
        params={
            "top_k": top_k_augmented,
            "question_embedding": query_embedding
        },
    )
    response = {
        "query": query,
        "results": []
    }
    for result_index, result_data in enumerate(retrieved):
        node = result_data["node"]
        score = result_data["score"]
        retrieved_node = KGNode(**node, score=score)
        response['results'].append(retrieved_node)
    return response


def enrich_retrieved_text(
        retrieved_response: Dict[str, Union[str, List[KGNode]]],
        top_k: int,
        neo4j_driver: Driver,
        logger: Any
) -> RetrieveResponse:

    retrieved_descendants = retrieved_response['results']
    retrieved_descendants_content = {}
    for node in retrieved_descendants:
        retrieved_descendants_content[node.id] = node

    # 1. For each retrieved text of Text node, find its immediate parent in
    # Parent={Section, SubSection, SubSubSection, SubSubSubSection, SubSubSubSubSection}
    retrieved_nodes_to_parents = {}
    parents = {}
    parents_metadata = {}
    for retrieved_node in retrieved_descendants:
        find_parent_query = """
            MATCH (n {id: $node_id}) 
            MATCH path = (n)-[*]->(parent)
            WHERE labels(parent) IN [['Section'], ['SubSection'], ['SubSubSection'], ['SubSubSubSection'], ['SubSubSubSubSection']]
            WITH parent, length(path) AS path_length
            ORDER BY path_length ASC
            LIMIT 1
            
            MATCH (u_doc)
            WHERE u_doc.id = parent.document_id
            MATCH (u_doc)-[:IS_DOCUMENT_OF]->(u_sub_category:SubCategory)
            MATCH (u_sub_category)-[:IS_SUB_CATEGORY_OF]->(u_category:Category)
            
            RETURN 
                parent, 
                u_doc.text AS document,
                u_doc.path AS document_path,
                u_sub_category.text AS sub_category,
                u_category.text AS category
        """
        extended_parent = execute_query(
            query=find_parent_query,
            neo4j_driver=neo4j_driver,
            logger=logger,
            params={"node_id": retrieved_node.id},
        )
        parent = KGNode(**extended_parent[0]['parent'])
        retrieved_nodes_to_parents[retrieved_node.id] = parent.id
        if parent.id not in parents.keys():
            parents[parent.id] = parent
        if parent.id not in parents_metadata.keys():
            parents_metadata[parent.id] = {
                "document": extended_parent[0]["document"],
                "document_path": extended_parent[0]["document_path"],
                "sub_category": extended_parent[0]["sub_category"],
                "category": extended_parent[0]["category"],
            }

    # 2. Group the retrieved Text nodes by their parents.
    unique_parents_to_retrieved_nodes = {}
    for node_id, parent_id in retrieved_nodes_to_parents.items():
        if parent_id not in unique_parents_to_retrieved_nodes.keys():
            unique_parents_to_retrieved_nodes[parent_id] = [node_id]
        else:
            unique_parents_to_retrieved_nodes[parent_id].append(node_id)

    # 3. Gather all the children content nodes of the parent.
    # Content={
    #     Example, ExampleTableTitle, ExampleText
    #     NoteBlock, NoteBlockText
    #     TableTitle, TableHeader, TableText
    #     Text, FormulaText, ImportantText, LogicalStatement, Note, ReferenceText, LinkText
    #     }
    parents_content = {}
    for parent_id, descendant_list in unique_parents_to_retrieved_nodes.items():
        fetch_descendant_query = """
        MATCH (parent {id: $parent_id})
        MATCH path = (parent)<-[*]-(descendant)
        WHERE 
            ANY(label IN labels(descendant) WHERE label IN [
                'Example', 'ExampleTableTitle', 'ExampleText', 
                'NoteBlock', 'NoteBlockText', 
                'TableTitle', 'TableHeader', 'TableText', 
                'Text', 'FormulaText', 'ImportantText', 
                'LogicalStatement', 'Note', 'ReferenceText', 'LinkText'
            ]) AND
            ALL(node IN tail(nodes(path)) WHERE ANY(label IN labels(node) WHERE label IN [
                'Example', 'ExampleTableTitle', 'ExampleText', 
                'NoteBlock', 'NoteBlockText', 
                'TableTitle', 'TableHeader', 'TableText', 
                'Text', 'FormulaText', 'ImportantText', 
                'LogicalStatement', 'Note', 'ReferenceText', 'LinkText'
            ]))
        WITH DISTINCT descendant.id AS unique_id, descendant
        RETURN descendant
        """
        descendant = execute_query(
            query=fetch_descendant_query,
            neo4j_driver=neo4j_driver,
            logger=logger,
            params={"parent_id": parent_id},
        )
        descendant = [desc['descendant'] for desc in descendant]
        # 4. Sort them by the order property, and concatenate the texts
        descendant = sorted(descendant, key=lambda x: x['order'])
        parents_content[parent_id] = descendant

    # 5. the concatenated text is the retrieved content
    enriched_retrieved_response = {
        'query': retrieved_response['query'],
        'results': []
    }
    results = []
    for parent_id, retrieved_descendant_id_list in unique_parents_to_retrieved_nodes.items():
        # parent content
        parent = parents[parent_id]
        parent_content = parents_content[parent_id]
        text_content = ""
        descendant_list = []
        for content in parent_content:
            text_content += content["text"]
            text_content += " "
            descendant = KGNode(id=content["id"],
                                text=content["text"],
                                page=content["page"],
                                type=content["type"],
                                document_id=content["document_id"],
                                order=content["order"])
            descendant_list.append(descendant)

        # descendant content
        # retrieved text content
        retrieved_descendant_list = []
        retrieved_descendant_scores = []
        for node_id in retrieved_descendant_id_list:
            retrieved_descendant = retrieved_descendants_content[node_id]
            retrieved_descendant_list.append(retrieved_descendant)
            retrieved_descendant_scores.append(retrieved_descendant.score)

        result_metadata = ResultMetadata(
            parent=parent,
            descendant=descendant_list,
            retrieved_descendant=retrieved_descendant_list,
            retrieved_score=retrieved_descendant_scores,
            document=parents_metadata[parent_id]["document"],
            document_path=parents_metadata[parent_id]["document_path"],
            sub_category=parents_metadata[parent_id]["sub_category"],
            category=parents_metadata[parent_id]["category"]
        )
        result = Result(text=text_content, metadata=result_metadata)
        results.append(result)

    # Sort the results by the maximum value of 'retrieved_score' in descending order
    results = sorted(
        results,
        key=lambda r: max(r.metadata.retrieved_score),
        reverse=True
    )
    results = results[:top_k]
    response = RetrieveResponse(query=retrieved_response['query'], results=results)
    return response


def main():
    from utils.initialization import get_neo4j_driver, get_embedding_client
    from common.logs import get_logger

    logger = get_logger()

    neo4j_driver = get_neo4j_driver()
    embedding_client, embedding_model_name = get_embedding_client()
    TOP_K = 5
    TOP_K_MULTIPLIER = 10
    query = "If I rent a building for my restaurant, who should pay the property taxes, me or the owner?"
    initial_response = retrieve_text(
        query=query,
        top_k=TOP_K,
        top_k_multiplier=TOP_K_MULTIPLIER,
        neo4j_driver=neo4j_driver,
        embedding_client=embedding_client,
        embedding_model_name=embedding_model_name,
        logger=logger
    )
    logger.info(initial_response)
    response = enrich_retrieved_text(retrieved_response=initial_response,
                                     top_k=TOP_K,
                                     neo4j_driver=neo4j_driver,
                                     logger=logger)

    pass


if __name__ == "__main__":
    main()
