import os
import asyncio
import base64
import io

from dotenv import load_dotenv
import httpx
import fitz
import networkx as nx
from pyvis.network import Network
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer

from paths import ROOT_PROJECT_PATH
from utils.initialization import get_neo4j_driver
from utils.neo4j_helpers import execute_query
from streamlit_utils import configure_streamlit
from common.logs import get_logger

logger = get_logger()

load_dotenv()
configure_streamlit()


def get_pyviz_htm(data):
    # Create a NetworkX graph
    G = nx.Graph()

    # Loop through the data and extract nodes and relationships
    for record in data:
        node_n = record['n']
        node_m = record['m']
        relationships = record['r']

        # Add nodes to the graph
        G.add_node(node_n['id'], label=node_n['text'], type=node_n['type'])
        G.add_node(node_m['id'], label=node_m['text'], type=node_m['type'])

        # Add relationship (edge) to the graph
        for rel in relationships:
            relationship_type = rel[1]  # 'IS_SECTION_OF'
            # Create the edge based on IDs and relationship type
            G.add_edge(node_n['id'], node_m['id'], label=relationship_type)

    # Create a pyvis Network object
    # net = Network(notebook=True)
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white")

    # Add nodes and edges to the pyvis Network
    for node, data in G.nodes(data=True):
        net.add_node(node, label=data['label'], title=f"Type: {data['type']}")

    for start, end, data in G.edges(data=True):
        net.add_edge(start, end, label=data['label'])

    # Render the network graph in Streamlit using pyvis
    net.set_options(
        """ 
        { 
            "nodes": { 
                "font": { 
                    "size": 10, 
                    "color": "#f8f8f2" 
                }, 
                "labelHighlightBold": true 
            },                                        
            "physics": { 
                "enabled": true, 
                "solver": "barnesHut", 
                "stabilization": { 
                    "enabled": true, 
                    "iterations": 30, 
                    "updateInterval": 10 
                }, 
                "barnesHut": { 
                    "gravitationalConstant": -200, 
                    "centralGravity": 0.1, 
                    "springLength": 500, 
                    "springConstant": 0.0001, 
                    "damping": 0.15 
                } 
            }, 
            "interaction": { 
                "dragNodes": true, 
                "hideEdgesOnDrag": false, 
                "hideNodesOnDrag": false 
            } 
        } 
        """
    )
    return net.generate_html()


def embed_pyvis_html_into_streamlit(graph_html: str) -> None:
    st.components.v1.html(f"""
                        <style>
                            /* Reset styles for HTML and body */
                            html, body {{
                                margin: 0;
                                padding: 0;
                                height: 100%;
                                width: 100%;
                                box-sizing: content-box; /* Disable border-box */
                                border: none;
                                background-color: #2E2E2E; /* Set dark background for the entire page */
                            }}

                            /* Universal reset for all elements inside */
                            *, *::before, *::after {{
                                margin: 0;
                                padding: 0;
                                border: none !important;
                                box-sizing: content-box !important; /* Ensure all sides follow content-box */
                            }}

                            /* Specific styles for the Pyvis container */
                            #pyvis-network {{
                                margin: 0;
                                padding: 0;
                                border: none !important; /* Remove any visible border */
                                box-sizing: content-box !important; /* Disable border-box for consistency */
                                background-color: transparent !important; /* Ensure Pyvis container itself remains transparent */
                                width: 100%;
                                height: 100%;
                            }}
                        </style>
                        {graph_html}
                    """, height=760)


# Function to extract specific pages from a PDF using PyMuPDF
def extract_pages_from_pdf(pdf_path, pages=None):
    pdf_document = fitz.open(pdf_path)
    pdf_writer = fitz.open()  # Create an empty PDF for writing

    if pages is None:
        # Extract all pages if pages argument is not provided
        pdf_writer.insert_pdf(pdf_document)
    else:
        for page_num in pages:
            page_num = page_num - 1  # Convert to zero-based index
            if 0 <= page_num < pdf_document.page_count:  # Ensure the page index is valid
                pdf_writer.insert_pdf(pdf_document, from_page=page_num, to_page=page_num)

    # Save the extracted pages to an in-memory buffer
    pdf_buffer = io.BytesIO()
    pdf_writer.save(pdf_buffer)
    pdf_writer.close()
    pdf_document.close()
    pdf_buffer.seek(0)
    return pdf_buffer


# Encode PDF to Base64
def pdf_to_base64(pdf_buffer):
    return base64.b64encode(pdf_buffer.read()).decode("utf-8")


def get_pdf_files(path):
    pdf_paths = []
    pdf_names = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".pdf"):
                file_path = os.path.join(root, file)
                pdf_paths.append(file_path)

                path_parts = file_path.split(os.sep)
                category = path_parts[-3]
                sub_category = path_parts[-2]
                document = os.path.splitext(path_parts[-1])[0].split("Web")[0].replace("_", " ")[:-1]
                pdf_name = f"{category}/{sub_category}/{document}"
                pdf_names.append(pdf_name)
    return pdf_paths, pdf_names


# Define the API endpoint
API_URL = os.getenv("RETRIEVE_API_URL", "http://127.0.0.1:8000/retrieve")
# API_URL = "http://127.0.0.1:8000/retrieve"
neo4j_driver = get_neo4j_driver()


# Function to call the API
# Function to call the API asynchronously
async def call_retrieve_api(query, top_k=5, top_k_multiplier: int = 10):
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            API_URL,
            json={"query": query, "top_k": top_k, "top_k_multiplier": top_k_multiplier}
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"Failed to retrieve: {response.text}"}


# Function to run async code inside a Streamlit app
def get_retrieve_result(query, top_k):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    result = loop.run_until_complete(call_retrieve_api(query, top_k))
    return result


def main():
    DATA_DIR = os.getenv('BASE_DATA_DIR')
    ATO_DIR = os.getenv('ATO_DIR')
    ato_data_dir = os.path.join(DATA_DIR, ATO_DIR)
    pdf_paths, pdf_names = get_pdf_files(ato_data_dir)

    # Initialize session state for history if it doesn't exist
    if 'history' not in st.session_state:
        st.session_state['history'] = []
    if 'retrieval_results' not in st.session_state:
        st.session_state['retrieval_results'] = None

    st.title("🏢 Australian Taxation Office")
    st.write("The ATO Document Assistant helps you work with ATO documents. It provides tools to explore, "
             "search, and get answers from tax-related content. Designed for bookkeepers, "
             "accountants, and business professionals.")
    # ui_width = st_javascript("window.innerWidth")
    # st.write(ui_width)

    tab_labels = ["🔁 Information Retrieval", "🔎 PDF Explorer", "💬 Chat with ATO"]
    tabs = st.tabs(tab_labels)
    for tab_index, tab in enumerate(tabs):
        with tab:
            # ================== Information Retrieval ==================
            if tab_labels[tab_index] == "🔁 Information Retrieval":
                header_col, input_col = st.columns([1, 3])
                with header_col:
                    st.header("🔁 Search Through ATO Documents")
                    st.write("Search or ask questions to find relevant parts of ATO documents.")
                with input_col:
                    number_col, chat_input_col = st.columns([1, 10])
                    with number_col:
                        user_top_k = st.number_input("Top-K most relevant results",
                                                     value=5, step=1, min_value=1)
                    with chat_input_col:
                        st.write("Question")
                        user_query = st.chat_input("Search through ATO documents...")

                # History
                col1, col2 = st.columns([1, 3])
                with col1:
                    with st.container(border=True):
                        st.subheader("History")

                        # Display the history
                        for idx, history_item in enumerate(st.session_state['history'][::-1]):
                            st.write(f"{idx + 1}. {history_item['query']}")
                            with st.expander(f"Results"):
                                for result_index, result in enumerate(history_item["results"]):
                                    text = result["text"]
                                    parent = result["metadata"]["parent"]
                                    descendant = result["metadata"]["descendant"]
                                    retrieved_descendant = result["metadata"]["retrieved_descendant"]

                                    parent_page = parent["page"]
                                    pages = {parent_page}
                                    for desc in descendant:
                                        pages.add(desc['page'])
                                    pages = sorted(list(pages))
                                    pages_str = "- ".join(map(str, pages))
                                    document = result["metadata"]["document"].capitalize()
                                    sub_category = result["metadata"]["sub_category"]
                                    category = result["metadata"]["category"]
                                    text_col, pdf_col = st.columns([3, 2])

                                    st.markdown(f"##### {result_index + 1}. {category}/{sub_category}/{document}/"
                                                f"{pages_str}")

                                    st.markdown(f"###### `{parent['type']}`: {parent['text']}")
                                    st.write(text)

                with col2:
                    if user_query:
                        with st.spinner("Fetching results..."):
                            # Call the retrieve API on submit
                            retrieval_response = get_retrieve_result(user_query, user_top_k)

                            # Display the API response
                            if "error" in retrieval_response:
                                st.error(retrieval_response["error"])
                            else:
                                # Updating the session state
                                query = retrieval_response['query']
                                results = retrieval_response['results']
                                # Store retrieval results in session state
                                st.session_state['retrieval_results'] = {
                                    'query': query,
                                    'results': results
                                }
                                # Add the query and results to the history
                                st.session_state['history'].append(
                                    {
                                        'query': query,
                                        'results': results
                                    }
                                )
                                st.rerun()

                    with st.container(border=True):
                        st.subheader("Retrieval")
                        # Display retrieval results from session state
                        if st.session_state['retrieval_results']:

                            retrieval_results = st.session_state['retrieval_results']

                            st.markdown(f"#### ● {retrieval_results['query']}")
                            for result_index, result in enumerate(retrieval_results['results']):
                                text = result["text"]
                                parent = result["metadata"]["parent"]
                                descendant = result["metadata"]["descendant"]
                                retrieved_descendant = result["metadata"]["retrieved_descendant"]

                                parent_page = parent["page"]
                                pages = {parent_page}
                                for desc in descendant:
                                    pages.add(desc['page'])
                                pages = sorted(list(pages))
                                pages_str = "- ".join(map(str, pages))
                                score = "{:.3f}".format(max(result["metadata"]["retrieved_score"]))
                                document = result["metadata"]["document"].capitalize()
                                document_path = result["metadata"]["document_path"]
                                sub_category = result["metadata"]["sub_category"]
                                category = result["metadata"]["category"]
                                with st.container(border=True):
                                    text_col, pdf_col = st.columns([3, 2])
                                    with text_col:
                                        st.markdown(f"#### {result_index + 1}. {category}/{sub_category}/{document}/"
                                                    f"{pages_str}")

                                        st.markdown(f"##### `{parent['type']}`: {parent['text']}")
                                        st.write(text)

                                        st.text(f"Max search score: {score}")

                                        table = "| Text | Score | Page |\n|------|-------|------|\n"
                                        for retrieved_node in retrieved_descendant:
                                            v_text = retrieved_node["text"]
                                            truncated_text = " ".join(v_text.split()[:5]) + " ..." if len(
                                                v_text.split()) > 5 else v_text
                                            score = "{:.3f}".format(retrieved_node["score"])
                                            page = retrieved_node["page"]  # Retrieve the page number

                                            table += f"| {truncated_text} | {score} | {page} |\n"

                                        st.markdown(table)

                                    with pdf_col:
                                        pdf_buffer = extract_pages_from_pdf(document_path, pages)
                                        base64_pdf = pdf_to_base64(pdf_buffer)
                                        iframe_code = f"""
                                        <div style="position: relative; width: 100%; padding-bottom: {0.8 * 100}%; height: 0; border: none;">
                                            <iframe 
                                                src="data:application/pdf;base64,{base64_pdf}" 
                                                style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; margin: 0; padding: 0;" 
                                                type="application/pdf">
                                            </iframe>
                                        </div>
                                        """
                                        st.markdown(iframe_code, unsafe_allow_html=True)

            # ================== PDF Explorer ==================
            elif tab_labels[tab_index] == "🔎 PDF Explorer":
                st.header("🔎 Explore ATO Documents")
                st.write("Browse and navigate ATO PDFs.")

                col1, col2, col3 = st.columns([1, 1.1, 1.8])
                # Selecting the PDF
                with col1:
                    with st.container(border=True):
                        selected_pdf_name = st.selectbox("Select PDF to view", pdf_names)
                        category = selected_pdf_name.split('/')[0]
                        sub_category = selected_pdf_name.split('/')[1]
                        document = selected_pdf_name.split('/')[2].capitalize()

                        # Metadata
                        st.markdown(
                            """
                            <style>
                            .large-text {{
                                font-size: 20px;
                            }}
                            table {{
                                font-size: 18px;
                                width: 100%;
                            }}
                            </style>
                            <table class="large-text">
                                <tr>
                                    <td><b>Category</b></td>
                                    <td>{}</td>
                                </tr>
                                <tr>
                                    <td><b>SubCategory</b></td>
                                    <td>{}</td>
                                </tr>
                                <tr>
                                    <td><b>Document</b></td>
                                    <td>{}</td>
                                </tr>
                            </table>
                            """.format(category, sub_category, document),
                            unsafe_allow_html=True
                        )

                # Showing the PDF
                with col2:
                    if selected_pdf_name:
                        selected_pdf_index = pdf_names.index(selected_pdf_name)
                        selected_pdf_path = pdf_paths[selected_pdf_index]
                        with st.container(border=True):
                            pdf_viewer(
                                input=selected_pdf_path,
                                # width=1000,
                                height=900,
                                pages_vertical_spacing=5,
                                render_text=True
                            )
                with col3:
                    with st.container(border=True):
                        st.subheader("Document Graph")
                        doc_path = "/Users/amirhossein/Projects/Personal/ATO_RAG/data/ATO/Businesses and organisations/Assets and property/property_Web_184b2878-2f88-4d62-b42c-c1bb1b5f08a0.pdf"
                        fetch_doc_graph_query = """
                        MATCH (n:Document {path: $path})
                        OPTIONAL MATCH (m)-[r*..1]->(n)  // Limit traversal to depth 3
                        RETURN DISTINCT n, m, r
                        """
                        doc_graph_data = execute_query(
                            fetch_doc_graph_query,
                            neo4j_driver,
                            logger,
                            params={
                                "path": doc_path
                            },
                        )
                        # st.write(doc_graph_data[0])
                        graph_html = get_pyviz_htm(doc_graph_data)
                        embed_pyvis_html_into_streamlit(graph_html)

            elif tab_labels[tab_index] == "💬 Chat with ATO":
                st.header("💬 Chat with ATO Documents")
                st.write("Ask questions about ATO documents, and the AI provides answers based on the content.")

                st.warning("Not implemented yet.")


if __name__ == "__main__":
    main()
