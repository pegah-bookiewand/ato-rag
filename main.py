import os
import uuid
from typing import Any
import tempfile
from dotenv import load_dotenv
import networkx as nx
import boto3
from botocore.exceptions import ClientError
from neo4j import GraphDatabase

from ingestion.utils.logs import get_logger
from ingestion.processing_utils import load_document, preprocessing_step, processing_step, postprocessing_step
from ingestion.utils.graph_utils import ingest_to_graph
from ingestion.utils.index_utils import generate_embeddings
from ingestion.utils.neo4j_utils import add_knowledge_graph_to_neo4j, delete_existing_graph, execute_query
from ingestion.utils.initialization import get_embedding_client

load_dotenv()


def data_ingestion_step(
        ato_data_dir: str,
        logger: Any
) -> nx.DiGraph:
    # initializing the knowledge graph
    logger.info("Initializing the knowledge graph KG...")
    KG = nx.DiGraph()

    # iterating over the subdirectories of ato_data_dir as each Category
    category_counter = 0
    sub_category_counter = 0
    document_counter = 0
    page_counter = 0
    for category in os.listdir(ato_data_dir):
        category_data_dir = os.path.join(ato_data_dir, category)
        # ignoring if each category_data_dir is not a directory
        if not os.path.isdir(category_data_dir):
            continue
        category_counter += 1

        # ============ Category ===============
        logger.info(f'================ Category: {category} ================')
        logger.info(f"Processing the Category: {category}, i.e., {category_data_dir}...")

        # creating the Category node
        # TODO: add other metadata to node, ie, paths, names, etc
        category_id = str(uuid.uuid4())
        KG.add_node(category_id, label="Category", text=category)

        # iterating over the subdirectories of category_data_dir as each SubCategory
        for sub_category in sorted(os.listdir(category_data_dir)):
            subcategory_data_dir = os.path.join(category_data_dir, sub_category)
            # ignoring if each subcategory_data_dir is not a directory
            if not os.path.isdir(subcategory_data_dir):
                continue
            sub_category_counter += 1

            # ============ SubCategory ===============
            logger.info(f'---------------- SubCategory: {sub_category} ----------------')
            logger.info(f"Processing the SubCategory: {sub_category}, i.e., {subcategory_data_dir}...")
            
            # Print all files in the subcategory directory
            logger.info(subcategory_data_dir)
            logger.info("Files in subcategory directory:")
            for file in sorted(os.listdir(subcategory_data_dir)):
                
                file_path = os.path.join(subcategory_data_dir, file)
                file_type = "Directory" if os.path.isdir(file_path) else "File"
                file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0
                logger.info(f"- {file_type}: {file} (Size: {file_size} bytes)")
            logger.info("------------------------")

            sub_category_id = str(uuid.uuid4())
            KG.add_node(sub_category_id, label="SubCategory", text=sub_category)
            KG.add_edge(sub_category_id, category_id, relationship_type="IS_SUB_CATEGORY_OF")

            # iterating over each PDF file within the subcategory_data_dir as each Document
            for document_file in sorted(os.listdir(subcategory_data_dir)):
                document_pdf_path = os.path.join(subcategory_data_dir, document_file)
                # ignoring if it isn't a PDF file
                if not os.path.isfile(document_pdf_path):
                    continue
                if document_file.split('.')[-1] != 'pdf':
                    continue
                
                # Print file details
                logger.info(f"Processing file: {document_file}")
                logger.info(f"Full path: {document_pdf_path}")
                
                # Skip specific files that have different font configurations
                if document_file.split('.')[0] in [
                    "non_commercial_losses_Web_a6a44d2e-7041-4d0d-9c55-335d0e7da61f",
                    "debt_and_equity_tests_guide_to_the_debt_and_equity_tests_Web_eae2ed53-2cc2-4b2c-9f4d-10da664b7e7a",
                    "gst_for_government_Web_d15153f2-61bf-4f78-8c02-8c3382079a08",
                    "privately_owned_and_wealthy_groups_Web_f355c707-7895-43b0-a050-1a3e44ed56b0",
                    "taxation_of_financial_arrangements_tofa_Web_4951b768-263b-4558-9a12-207966d9690b",
                    "support_for_individuals_and_employees_Web_78e1b1df-c952-4cf1-b0ee-2009f9b473d8",
                    "excise_equivalent_goods_imports_Web_a04fbc62-c7cd-4342-90ba-a08cd9b59214",
                    'einvoicing_Web_cffc49f0-799d-4d80-aab1-ab924ce12865',  # new font sizes
                    "jobs_and_employment_types_Web_c4810e59-226e-482f-a427-e3f856e5e59a",  # new font sizes
                    "private_health_insurance_rebate_Web_e0e9fe64-117a-4024-b3d9-770218d1d67f",  # new font sizes
                    "interest_we_charge_Web_e9831e49-6970-402a-8e94-9579159cc428",  # new font sizes
                ]:
                    logger.info(f"Skipping file due to font configuration: {document_file}")
                    continue
                if document_file not in [
                    "property_Web_184b2878-2f88-4d62-b42c-c1bb1b5f08a0.pdf"
                ]:
                    continue
                document = '-'.join(document_file.split('.')[0].split('_')[:-1])
                logger.info(f"Document name after processing: {document}")
                logger.info(f'................ Document: {document} ................')
                logger.info(f"Processing the Document: {document}, i.e., {document_pdf_path}...")

                # TODO: Add metadata to the Document node such as name
                document_id = str(uuid.uuid4())
                KG.add_node(document_id, label="Document", text=document)
                KG.add_edge(document_id, sub_category_id, relationship_type="IS_DOCUMENT_OF")

                # loading the document
                doc = load_document(document_pdf_path=document_pdf_path, logger=logger)

                # preprocessing the document into a dataframe
                doc_df = preprocessing_step(doc=doc, logger=logger)

                # classifying each line of the doc dataframe
                doc_df = processing_step(doc_df=doc_df, logger=logger)

                # postprocessing the doc dataframe by merging the same types into a single lines
                processed_df = postprocessing_step(doc_df=doc_df, logger=logger)

                # populating the knowledge graph
                KG = ingest_to_graph(KG=KG, processed_df=processed_df, document_id=document_id, logger=logger)
                document_counter += 1
                page_counter += processed_df['page'].max()

    logger.info(f"{page_counter} pages processed, which belong to "
                f"{document_counter} documents across "
                f"{sub_category_counter} sub-categories in {category_counter} categories.")
    logger.info("NetworkX knowledge graph KG created and populated successfully.")
    return KG


def download_from_s3(bucket: str, prefix: str, logger: Any) -> str:
    """Download ATO files from S3 to temporary directory"""
    s3 = boto3.client('s3')
    temp_dir = tempfile.mkdtemp()
    
    logger.info(f"Starting download from S3 bucket: {bucket} with prefix: {prefix}")
    logger.info(f"Created temporary directory: {temp_dir}")
    
    try:
        # List objects in S3
        file_count = 0
        total_size = 0
        
        logger.info("Listing objects in S3...")
        paginator = s3.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get('Contents', []):
                # Get the relative path
                relative_path = obj['Key'][len(prefix):].lstrip('/')
                local_path = os.path.join(temp_dir, relative_path)
                file_size = obj['Size']
                
                # Create subdirectories if needed
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                
                # Download file
                logger.info(f"Downloading {obj['Key']} ({file_size/1024/1024:.2f} MB) to {local_path}")
                s3.download_file(bucket, obj['Key'], local_path)
                
                file_count += 1
                total_size += file_size
                
                if file_count % 10 == 0:  # Log progress every 10 files
                    logger.info(f"Downloaded {file_count} files ({total_size/1024/1024:.2f} MB)")
        
        logger.info(f"Download completed. Total: {file_count} files ({total_size/1024/1024:.2f} MB)")
        logger.info(f"Files downloaded to: {temp_dir}")
        
        return temp_dir
                
    except ClientError as e:
        logger.error(f"Error downloading from S3: {e}")
        # Clean up temp dir in case of error
        import shutil
        shutil.rmtree(temp_dir)
        raise
    except Exception as e:
        logger.error(f"Unexpected error during download: {e}")
        # Clean up temp dir in case of error
        import shutil
        shutil.rmtree(temp_dir)
        raise

def index_neo4j_knowledge_graph(neo4j_driver: Any, logger: Any):
    logger.info("Starting index_neo4j_knowledge_graph function...")
    DATA_DIR = os.getenv('BASE_DATA_DIR')
    EMBEDDING_CHECKPOINTS_DIR = os.getenv('EMBEDDING_CHECKPOINTS_DIR')
    embedding_dir = os.path.join(DATA_DIR, EMBEDDING_CHECKPOINTS_DIR)
    print("embedding_dir", embedding_dir)

    # initialization
    os.makedirs(embedding_dir, exist_ok=True)
    embedding_client, embedding_model_name = get_embedding_client()

    # ================ Creating vector index on the text property of Text nodes ================
    create_index_query = """
    CREATE VECTOR INDEX text_embedding IF NOT EXISTS
    FOR (n:Text) ON (n.text_embedding)
    OPTIONS {
      indexConfig: {
        `vector.dimensions`: 3072,
        `vector.similarity_function`: 'cosine'
      }
    }
    """

    res = execute_query(create_index_query, neo4j_driver, logger)
    logger.info(res)

    show_index_query = """
    SHOW VECTOR INDEXES
    """
    res = execute_query(show_index_query, neo4j_driver, logger)
    logger.info(res)

    # computing embeddings
    generate_embeddings(neo4j_driver=neo4j_driver,
                        embedding_client=embedding_client,
                        embedding_model_name=embedding_model_name,
                        embedding_dir=embedding_dir,
                        logger=logger)


def main():
    # ========= configurations =========
    logger = get_logger()
    try:
        # Neo4j
        NEO4J_URL = os.getenv("NEO4J_URL")
        NEO4J_USER = os.getenv("NEO4J_USER")
        NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
        neo4j_driver = GraphDatabase.driver(NEO4J_URL, auth=(NEO4J_USER, NEO4J_PASSWORD))
        logger.info(f"Neo4j connection is initialized at {NEO4J_URL}")
        
        env = os.getenv('ENV', 'local').lower()
        
        if env == 'local':
            # Use local directory for development
            base_data_dir = os.getenv('BASE_DATA_DIR')
            logger.info(f"base_data_dir: {base_data_dir}")
            ato_dir = os.getenv('ATO_DIR')
            data_path = base_data_dir + '/' + ato_dir

            logger.info(f"Using local data directory: {data_path}")
        else:
            # Get S3 details and download files
            s3_bucket = os.environ['S3_BUCKET']
            s3_prefix = os.environ['S3_PREFIX']
            
            logger.info("Starting S3 download process...")
            data_path = download_from_s3(s3_bucket, s3_prefix, logger)
            data_path = os.path.join(data_path, 'ATO')  # Add ATO subdirectory
        
        
        try:
            # Process files and create knowledge graph
            KG = data_ingestion_step(
                ato_data_dir=data_path,
                logger=logger
            )

            # adding the knowledge graph KG to Neo4j
            delete_existing_graph(neo4j_driver=neo4j_driver, logger=logger)
            add_knowledge_graph_to_neo4j(kg=KG, neo4j_driver=neo4j_driver, logger=logger)
            
            logger.info("Ingestion pipeline is completed.")

        except Exception as e:
            logger.error(f"Error in data_ingestion_step: {str(e)}")
        try: 
            index_neo4j_knowledge_graph(neo4j_driver=neo4j_driver, logger=logger)
        except Exception as e:
            logger.error(f"Error in index_neo4j_knowledge_graph: {str(e)}")
        finally:
            # Clean up temporary directory only if we downloaded from S3
            if env != 'local' and data_path:
                logger.info(f"Cleaning up temporary directory: {os.path.dirname(data_path)}")
                import shutil
                shutil.rmtree(os.path.dirname(data_path))
                logger.info("Cleanup completed")
        
        # After successful completion, set service desired count to 0 only in non-local environment
        if env != 'local':
            ecs = boto3.client('ecs')
            cluster_name = os.environ.get('ECS_CLUSTER_NAME')
            service_name = os.environ.get('ECS_SERVICE_NAME')
            
            logger.info(f"Setting desired count to 0 for service {service_name}")
            ecs.update_service(
                cluster=cluster_name,
                service=service_name,
                desiredCount=0
            )
            logger.info("Service desired count set to 0")

    except Exception as e:
        logger.error(f"Error in main process: {str(e)}")
        raise
    finally:
        logger.info("Process completed")


if __name__ == "__main__":
    main()
