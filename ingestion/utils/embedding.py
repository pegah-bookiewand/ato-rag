from typing import Tuple, List, Dict, Union, Generator

from openai import AzureOpenAI
import tiktoken


def get_embedding(
        text: Union[List[str], str],
        embedding_client: Union[AzureOpenAI],
        embedding_model_name: str
) -> List[List[float]]:
    response = embedding_client.embeddings.create(
        input=text,
        model=embedding_model_name
    )
    embeddings = []
    for embedding_object in response.data:
        embeddings.append(embedding_object.embedding)
    if isinstance(text, str):
        embeddings = embeddings[0]
    return embeddings


def get_batch_loader(
        node_list: List[Dict],
        embedding_model_name: str = "text-embedding-3-large"
) -> Generator[List[Tuple[str, str]], None, None]:
    """
    Creates a batch generator for embedding texts using OpenAI's embedding model.

    Args:
        node_list (List[Dict]): A list of node dictionaries to be embedded.
        embedding_model_name (str): The name of the embedding model (default: "text-embedding-3-large").

    Returns:
        A generator that yields batches of texts, ensuring that each batch:
        - Does not exceed the token limit (8192 tokens).
        - Does not exceed the text count limit (2048 texts).
    """
    # Initialize the tokenizer for the model
    tokenizer = tiktoken.encoding_for_model(embedding_model_name)

    # Define the maximum token limit and batch size
    MAX_TOKENS_PER_BATCH = 8192  # Token limit for text-embedding-3-large
    MAX_TEXTS_PER_BATCH = 2048   # Maximum number of texts per batch

    def batch_loader():
        """
        A generator that yields batches of texts, ensuring that each batch:
        - Does not exceed the token limit (8192 tokens).
        - Does not exceed the text count limit (2048 texts).
        """
        current_batch = []
        current_token_count = 0

        for node in node_list:
            # Tokenize the text and count the tokens
            node_id = node['id']
            node_category = node['category']
            node_sub_category = node['sub_category']
            node_document = node['document']
            node_page = node['page']
            node_order = node['order']
            node_text = node['text']

            token_count = len(tokenizer.encode(node_text))

            # Check if adding this text would exceed the token or text count limits
            if (current_token_count + token_count > MAX_TOKENS_PER_BATCH) or (len(current_batch) >= MAX_TEXTS_PER_BATCH):
                # Yield the current batch if limits are exceeded
                yield current_batch
                # Start a new batch
                current_batch = []
                current_token_count = 0

            # Add the text to the current batch
            current_batch.append(
                (node_id, node_category, node_sub_category, node_document, node_page, node_order, node_text)
            )
            current_token_count += token_count

        # Yield the last batch if it contains any texts
        if current_batch:
            yield current_batch

    return batch_loader()
