from typing import Any

import networkx as nx
import pandas as pd


def get_relationship_type(node_label: str) -> str:
    # ingest section nodes and intra-section hierarchical edges
    # IS_SUB_SECTION_OF
    # IS_SECTION_SUMMARY_OF
    # IS_SUB_SUB_SECTION_OF
    # IS_SUB_SUB_SUB_SECTION_OF
    # IS_MENTIONED_IN
    # IS_TABLE_OF_CONTENT_CARD_SUMMARY_OF
    # IS_LAST_UPDATE_OF
    # IS_LAST_UPDATE_DATE_OF
    # IS_TABLE_OF
    # IS_TABLE_HEADER_OF
    # IS_TABLE_TEXT_OF
    # IS_EXAMPLE_OF
    # IS_EXAMPLE_TEXT_OF
    # IS_ADDITION_INFO_FOR
    # IS_CONTENT_OF
    if node_label == "SectionSummary":
        relationship_type = "IS_SECTION_SUMMARY_OF"
    elif node_label == "TableOfContentCard":
        relationship_type = "IS_MENTIONED_IN"
    elif node_label == "TableOfContentCardSummary":
        relationship_type = "IS_TABLE_OF_CONTENT_CARD_SUMMARY_OF"
    elif node_label == "Code":
        relationship_type = "IS_SECTION_CODE_OF"
    elif node_label == "LastUpdate":
        relationship_type = "IS_LAST_UPDATE_OF"
    elif node_label == "Date":
        relationship_type = "IS_LAST_UPDATE_DATE_OF"
    elif node_label in ["Text", "LinkText", "ReferenceText",
                        "ImportantText", "LogicalStatement", "Note"]:
        relationship_type = "IS_CONTENT_OF"
    elif node_label in ["SeeAlso", "FindOutAbout"]:
        relationship_type = "IS_ADDITION_INFO_FOR"
    elif node_label == "SubSection":
        relationship_type = "IS_SUB_SECTION_OF"
    elif node_label == "SubSubSection":
        relationship_type = "IS_SUB_SUB_SECTION_OF"
    elif node_label == "SubSubSubSection":
        relationship_type = "IS_SUB_SUB_SUB_SECTION_OF"
    elif node_label == "SubSubSubSubSection":
        relationship_type = "IS_SUB_SUB_SUB_SUB_SECTION_OF"
    elif node_label == "TableTitle":
        relationship_type = "IS_TABLE_OF"
    elif node_label == "ExampleTableTitle":
        relationship_type = "IS_TABLE_OF"
    elif node_label == "TableHeader":
        relationship_type = "IS_TABLE_HEADER_OF"
    elif node_label == "TableText":
        relationship_type = "IS_TABLE_TEXT_OF"
    elif node_label == "Example":
        relationship_type = "IS_EXAMPLE_OF"
    elif node_label == "ExampleText":
        relationship_type = "IS_EXAMPLE_TEXT_OF"
    elif node_label == "LinkButton":
        relationship_type = "IS_LINK_BUTTON_OF"
    elif node_label == "FormulaText":
        relationship_type = "IS_FORMULA_TEXT_OF"
    elif node_label == "Caption":
        relationship_type = "IS_CAPTION_OF"
    elif node_label == "NoteBlock":
        relationship_type = "IS_NOTE_BLOCK_OF"
    elif node_label == "NoteBlockText":
        relationship_type = "IS_NOTE_BLOCK_TEXT_OF"
    else:
        raise NotImplementedError
    return relationship_type


def get_parent_id(
        section_df: pd.DataFrame,
        node_label: str,
        row_number: int
) -> str:
    # TODO: use match case syntax
    section_df_restricted = section_df.copy().reset_index(drop=True)

    if node_label == "SectionSummary":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label == "TableOfContentCard":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label == "TableOfContentCardSummary":
        section_df_restricted = section_df_restricted.loc[:row_number]
        # parent is the latest TableOfContentCard
        parent = section_df_restricted[section_df_restricted["type"] == "TableOfContentCard"].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "Code":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label == "LastUpdate":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label == "Date":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label in ["Text", "LinkText", "ReferenceText", "ImportantText",
                        "LogicalStatement", "Note", "FormulaText", "Caption"]:
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection",
             "SeeAlso", "FindOutAbout"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label in ["SeeAlso", "FindOutAbout"]:
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "SubSection":
        # parent is Section
        parent = section_df_restricted[section_df_restricted["type"] == "Section"]
        if len(parent) == 1:
            parent_id = parent["id"].item()
        else:
            raise ValueError

    elif node_label == "SubSubSection":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "SubSubSubSection":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]
    elif node_label == "SubSubSubSubSection":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "TableTitle":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "ExampleTableTitle":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"] == "Example"].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "TableHeader":
        section_df_restricted = section_df_restricted.loc[:row_number]
        table_title_df = section_df_restricted[section_df_restricted["type"] == "TableTitle"]
        if len(table_title_df) > 0:
            parent = table_title_df.iloc[-1]
        else:
            parent = section_df_restricted[section_df_restricted["type"].isin(
                ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection"])
            ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "TableText":
        section_df_restricted = section_df_restricted.loc[:row_number]
        table_title_df = section_df_restricted[section_df_restricted["type"] == "TableTitle"]
        if len(table_title_df) > 0:
            parent = table_title_df.iloc[-1]
        else:
            parent = section_df_restricted[section_df_restricted["type"].isin(
                ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection"])
            ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "Example":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "ExampleText":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"] == "Example"].iloc[-1]
        parent_id = parent["id"]

    elif node_label == "LinkButton":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]
    elif node_label == "NoteBlock":
        section_df_restricted = section_df_restricted.loc[:row_number]
        parent = section_df_restricted[section_df_restricted["type"].isin(
            ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection"])
        ].iloc[-1]
        parent_id = parent["id"]
    elif node_label == "NoteBlockText":
        section_df_restricted = section_df_restricted.loc[:row_number]
        if len(section_df_restricted[section_df_restricted["type"] == "NoteBlock"]) > 0:
            parent = section_df_restricted[section_df_restricted["type"] == "NoteBlock"].iloc[-1]
        else:
            parent = section_df_restricted[section_df_restricted["type"].isin(
                ["Section", "SubSection", "SubSubSection", "SubSubSubSection", "SubSubSubSubSection"])
            ].iloc[-1]
        parent_id = parent["id"]
    else:
        raise NotImplementedError

    return parent_id


def add_next_content_edges(
        KG: nx.DiGraph,
        document_KG: nx.DiGraph,
        parent_label: str
) -> nx.DiGraph:
    parent_nodes = [node for node, attr in document_KG.nodes(data=True) if attr.get("label") == parent_label]
    sorted_parent_nodes = sorted(parent_nodes, key=lambda node: document_KG.nodes[node]["order"])
    for parent_node in sorted_parent_nodes:
        content_nodes = [
            node for node in document_KG.predecessors(parent_node)
            if document_KG.nodes[node].get("label") in ["TableTitle", "TableHeader", "TableText",
                                                        "Example", "ExampleText", "Text", "ImportantText",
                                                        "LogicalStatement", "Note", "ReferenceText", "LinkText",
                                                        "SeeAlso", "FindOutAbout", "NoteBlock", "NoteBlockText",
                                                        "LinkButton"]
        ]
        sorted_content_nodes = sorted(content_nodes, key=lambda node: document_KG.nodes[node]["order"])
        for i in range(len(sorted_content_nodes) - 1):
            KG.add_edge(sorted_content_nodes[i], sorted_content_nodes[i + 1], relationship_type="NEXT_CONTENT")
    return KG


def ingest_to_graph(
        KG: nx.DiGraph,
        processed_df: pd.DataFrame,
        document_id: str,
        logger: Any
) -> nx.DiGraph:
    logger.info("Ingesting the processed DataFrame into the NetworkX knowledge graph KG...")
    # partitioning the processed dataframe by Section
    section_indices = processed_df[processed_df['type'] == 'Section'].index.tolist()
    section_indices.append(len(processed_df))
    section_dfs = {}
    for i in range(len(section_indices) - 1):
        start_idx = section_indices[i]
        end_idx = section_indices[i + 1]
        section_dfs[i + 1] = processed_df.iloc[start_idx:end_idx]

    # iterating over each Section
    for section_idx in sorted(section_dfs.keys()):
        section_df = section_dfs[section_idx]

        # iterating over rows of each Section
        for row_number, (row_idx, row) in enumerate(section_df.iterrows()):
            # ignoring PrintLabel nodes
            if row["type"] == "PrintLabel":
                continue
            # adding the node
            node_id = row["id"]
            node_attributes = {
                "label": row["type"],
                "text": row["text"],
                "page": row["page"],
                "order": row_idx,
                "document_id": document_id
            }
            KG.add_node(node_id, **node_attributes)

            # adding the edges of each Section
            if row["type"] != "Section":
                # deciding relationship type
                relationship_type = get_relationship_type(node_label=row["type"])

                # deciding the parent
                try:
                    parent_id = get_parent_id(section_df=section_df,
                                              node_label=row["type"],
                                              row_number=row_number)
                except Exception as e:
                    pass
                    pass

                # connecting to parent
                KG.add_edge(u_of_edge=node_id,
                            v_of_edge=parent_id,
                            relationship_type=relationship_type)

    # ingest intra-section order edges
    document_KG = KG.subgraph(processed_df["id"].to_list()).copy()

    # adding NEXT_SECTION
    section_nodes = [node for node, attr in document_KG.nodes(data=True) if
                     attr.get("label") == "Section"]
    sorted_sections = sorted(section_nodes, key=lambda node: document_KG.nodes[node]["order"])
    for i in range(len(sorted_sections) - 1):
        KG.add_edge(sorted_sections[i], sorted_sections[i + 1], relationship_type="NEXT_SECTION")

    # adding NEXT_SUB_SECTION, NEXT_SUB_SUB_SECTION, NEXT_SUB_SUB_SUB_SECTION, NEXT_SUB_SUB_SUB_SUB_SECTION
    for section_node in sorted_sections:
        # NEXT_SUB_SECTION
        sub_section_nodes = [
            node for node in document_KG.predecessors(section_node)
            if document_KG.nodes[node].get("label") == "SubSection" and document_KG.edges[
                node, section_node].get(
                "relationship_type") == "IS_SUB_SECTION_OF"
        ]
        sorted_sub_sections = sorted(sub_section_nodes,
                                     key=lambda node: document_KG.nodes[node]["order"])
        for i in range(len(sorted_sub_sections) - 1):
            KG.add_edge(sorted_sub_sections[i], sorted_sub_sections[i + 1],
                        relationship_type="NEXT_SUB_SECTION")

        # NEXT_SUB_SUB_SECTION
        for sub_section_node in sorted_sub_sections:
            sub_sub_section_nodes = [
                node for node in document_KG.predecessors(sub_section_node)
                if document_KG.nodes[node].get("label") == "SubSubSection" and document_KG.edges[
                    node, sub_section_node].get(
                    "relationship_type") == "IS_SUB_SUB_SECTION_OF"
            ]
            sorted_sub_sub_sections = sorted(sub_sub_section_nodes,
                                             key=lambda node: document_KG.nodes[node]["order"])
            for i in range(len(sorted_sub_sub_sections) - 1):
                KG.add_edge(sorted_sub_sub_sections[i], sorted_sub_sub_sections[i + 1],
                            relationship_type="NEXT_SUB_SUB_SECTION")

            # NEXT_SUB_SUB_SUB_SECTION
            for sub_sub_section_nodes in sorted_sub_sub_sections:
                sub_sub_sub_section_nodes = [
                    node for node in document_KG.predecessors(sub_sub_section_nodes)
                    if document_KG.nodes[node].get("label") == "SubSubSubSection" and document_KG.edges[
                        node, sub_sub_section_nodes].get(
                        "relationship_type") == "IS_SUB_SUB_SUB_SECTION_OF"
                ]
                sorted_sub_sub_sub_section_nodes = sorted(sub_sub_sub_section_nodes,
                                                          key=lambda node: document_KG.nodes[node][
                                                              "order"])
                for i in range(len(sorted_sub_sub_sub_section_nodes) - 1):
                    KG.add_edge(sorted_sub_sub_sub_section_nodes[i],
                                sorted_sub_sub_sub_section_nodes[i + 1],
                                relationship_type="NEXT_SUB_SUB_SUB_SECTION")

                # NEXT_SUB_SUB_SUB_SUB_SECTION
                for sub_sub_sub_section_nodes in sub_sub_sub_section_nodes:
                    sub_sub_sub_sub_section_nodes = [
                        node for node in document_KG.predecessors(sub_sub_sub_section_nodes)
                        if document_KG.nodes[node].get("label") == "SubSubSubSubSection" and
                           document_KG.edges[node, sub_sub_sub_section_nodes].get(
                               "relationship_type") == "IS_SUB_SUB_SUB_SUB_SECTION_OF"
                    ]
                    sorted_sub_sub_sub_sub_section_nodes = sorted(sub_sub_sub_sub_section_nodes,
                                                                  key=lambda node:
                                                                  document_KG.nodes[node][
                                                                      "order"])
                    for i in range(len(sorted_sub_sub_sub_sub_section_nodes) - 1):
                        KG.add_edge(sorted_sub_sub_sub_sub_section_nodes[i],
                                    sorted_sub_sub_sub_sub_section_nodes[i + 1],
                                    relationship_type="NEXT_SUB_SUB_SUB_SUB_SECTION")

    # NEXT_CONTENT (CONTENT=
    # {TableTitle, TableHeader, TableText,
    # Example, ExampleText,
    # Text, ImportantText, LogicalStatement, Note, ReferenceText, LinkText
    # SeeAlso, FindOutAbout}
    # )
    # from SeeAlso
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="SeeAlso")

    # from FindOutAbout
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="FindOutAbout")

    # from Example
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="Example")

    # from SubSubSubSubSection
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="SubSubSubSubSection")

    # from SubSubSubSection
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="SubSubSubSection")

    # from SubSubSection
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="SubSubSection")

    # from SubSection
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="SubSection")

    # from Section
    KG = add_next_content_edges(KG=KG, document_KG=document_KG, parent_label="Section")

    # NEXT_TABLE_OF_CONTENT_CARD
    section_nodes = [node for node, attr in document_KG.nodes(data=True) if
                     attr.get("label") == "Section"]
    sorted_section_nodes = sorted(section_nodes, key=lambda node: document_KG.nodes[node]["order"])
    for section_node in sorted_section_nodes:
        table_of_content_nodes = [
            node for node in document_KG.predecessors(section_node)
            if document_KG.nodes[node].get("label") == "TableOfContentCard"
        ]
        sorted_table_of_content_nodes = sorted(table_of_content_nodes,
                                               key=lambda node: document_KG.nodes[node]["order"])
        for i in range(len(sorted_table_of_content_nodes) - 1):
            KG.add_edge(sorted_table_of_content_nodes[i], sorted_table_of_content_nodes[i + 1],
                        relationship_type="NEXT_TABLE_OF_CONTENT_CARD")

    # IS_SECTION_OF
    for section_node in sorted_section_nodes:
        KG.add_edge(section_node, document_id, relationship_type="IS_SECTION_OF")
    logger.info("Ingestion to NetworkX KG is completed.")
    return KG

