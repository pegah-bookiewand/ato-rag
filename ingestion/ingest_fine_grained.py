import os
import uuid
import time
import math
from typing import Tuple, List, Dict

import fitz
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import DBSCAN
from scipy.stats import mode
from PIL import Image
import cv2
import matplotlib.colors as mcolors


from paths import ROOT_PROJECT_PATH

CLASSIFICATION_RULES = [
    {'font_size': 21.0, 'style': 'bold', 'bg_color': 'X', 'type': 'Section'},
    {'font_size': 18.0, 'style': 'bold', 'bg_color': 'X', 'type': 'SubSection'},
    {'font_size': 18.0, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 15.0, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'TableOfContentCard'},
    {'font_size': 15.0, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'SubSubSection'},
    {'font_size': 15.0, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 13.5, 'style': 'regular', 'bg_color': 'X', 'type': 'SectionSummary'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#ebf7fd', 'type': 'NoteBlock'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#ff0000', 'type': 'NoteBlock'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': 'X', 'type': 'TableTitle'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'TableTitle'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'SubSubSubSection'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'ExampleTableTitle'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': 'X', 'type': 'TableHeader'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': '#fdfdfd', 'type': 'TableHeader'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': '#fefefe', 'type': 'TableHeader'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': 'X', 'type': 'SubSubSubSubSection'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#ebf7fd', 'type': 'NoteBlockText'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#f5f5f5', 'type': 'TableOfContentCardSummary'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#f5f5f5', 'type': 'TableText'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#f5f5f5', 'type': 'ExampleText'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#ffffff', 'type': 'Text'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#fefefe', 'type': 'FormulaText'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'SeeAlso'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'TableTitle'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'FindOutAbout'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'ImportantText'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'LogicalStatement'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'Note'},
    {'font_size': 11.25, 'style': 'bold', 'bg_color': '#f5f5f5', 'type': 'Example'},
    {'font_size': 11.25, 'style': 'italic', 'bg_color': 'X', 'type': 'ReferenceText'},
    {'font_size': 11.0, 'style': 'regular', 'bg_color': '#ebf7fd', 'type': 'NoteBlockText'},
    {'font_size': 10.5, 'style': 'regular', 'bg_color': 'X', 'type': 'Code'},
    {'font_size': 10.5, 'style': 'regular', 'bg_color': 'X', 'type': 'PrintLabel'},
    {'font_size': 10.5, 'style': 'bold', 'bg_color': '#3744ca', 'type': 'LinkButton'},
    {'font_size': 9.84, 'style': 'regular', 'bg_color': '#ffffff', 'type': 'Caption'},
    {'font_size': 9.03, 'style': 'regular', 'bg_color': '#0000ff', 'type': 'PrintLabel'},
    {'font_size': 9.0, 'style': 'bold', 'bg_color': 'X', 'type': 'LastUpdate'},
    {'font_size': 9.0, 'style': 'regular', 'bg_color': 'X', 'type': 'Date'},
    {'font_size': 11.25, 'style': 'regular', 'bg_color': '#0000ff', 'type': 'LinkText'}
]
CLASSIFICATION_RULES = pd.DataFrame.from_records(data=CLASSIFICATION_RULES)


def merge_vertical_lines(lines, x_tolerance=5, y_tolerance=10):
    # Sort the lines by their x-coordinates (this helps in easier grouping)
    lines = sorted(lines, key=lambda line: line[0])

    merged_lines = []  # List to store the merged lines
    current_line = None

    for line in lines:
        x1, y1, x2, y2 = line

        # If there is no current line or if the current line and the new line are not close enough, save the current line and start a new group
        if current_line is None:
            current_line = [x1, y1, x2, y2]
        else:
            cx1, cy1, cx2, cy2 = current_line

            # Check if the x-coordinates are close enough
            if abs(cx1 - x1) <= x_tolerance:
                # Merge the y-coordinates by extending the line
                current_line = [cx1, min(cy1, y1), cx2, max(cy2, y2)]
            else:
                # If they are too far apart, finalize the current line and start a new one
                merged_lines.append(tuple(current_line))
                current_line = [x1, y1, x2, y2]

    # Append the last line
    if current_line:
        merged_lines.append(tuple(current_line))

    return merged_lines


def preprocessing_step(file_path):
    doc = fitz.open(file_path)

    # List to store all extracted data for creating a DataFrame
    extracted_data = []

    # RGB for "link color" detection (custom color you provided)
    LINK_COLOR_RGB = (65024, 14336, 17408)

    # Iterate through each page in the PDF
    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img_array = np.array(img)

        line_img_array = img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=5, threshold2=25, apertureSize=3)
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=20,
                                minLineLength=1, maxLineGap=5)

        # Post-process detected lines
        vertical_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(abs(y2 - y1), abs(x2 - x1)) * (180 / np.pi)

                # Filter lines close to vertical (within a small angle range)
                if angle > 85 and angle < 95:  # Allow 5 degrees tolerance from vertical
                    # Filter by minimum length
                    length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                    if length >= 50:
                        vertical_lines.append((x1, y1, x2, y2))
        # vertical_lines = merge_vertical_lines(lines=vertical_lines, x_tolerance=10)
        # for x1, y1, x2, y2 in vertical_lines:
        #     cv2.line(line_img_array, (x1, y1), (x2, y2), (0, 255, 0), 5)
        if page_num == 20:
            pass

        # Extract text blocks and metadata
        blocks = page.get_text("dict")['blocks']

        # Extract explicit hyperlinks
        for link in page.get_links():
            if "uri" in link:  # Check for external hyperlinks
                extracted_data.append({
                    "page": page_num + 1,
                    "font_size": None,
                    "y_position": None,
                    "text": None,
                    "bold": None,
                    "italic": None,
                    "underlined": None,
                    "color": None,
                    "background_color": None,
                    "link": link["uri"],
                    "num_vertical_lines": 0  # No vertical lines for hyperlinks
                })

        # Extract text spans with styles, font sizes, and absolute positions
        for block in blocks:
            if 'lines' in block:  # Ensure this block has lines of text
                for line in block['lines']:
                    for span in line['spans']:

                        text = span['text'].strip()
                        if text == 'n/a':
                            pass
                        if page_num == 20:
                            pass
                        font_size = round(span['size'], 2)
                        font_name = span['font'].lower()
                        font_color = span.get('color', 0)  # Get color as integer
                        y_position = round(span['bbox'][1], 2)  # Top y-coordinate

                        # Convert color to RGB
                        red = int((font_color >> 16) & 0xff * 255)  # Red channel
                        green = int((font_color >> 8) & 0xff * 255)  # Green channel
                        blue = int(font_color & 0xff * 255)  # Blue channel
                        color_rgb = (red, green, blue)

                        # Detect styles
                        is_bold = "bold" in font_name
                        is_italic = "italic" in font_name or "oblique" in font_name
                        is_link_color = color_rgb == LINK_COLOR_RGB  # Text is link color

                        bbox = [int(coord) for coord in span['bbox']]
                        x0, y0, x1, y1 = bbox
                        cropped = img_array[y0:y1, x0:x1]
                        if cropped.size > 0:
                            # Reshape cropped to isolate the color channels
                            rgb_background_color = mode(cropped, axis=(0, 1)).mode
                            hex_background_color = mcolors.to_hex([c / 255 for c in rgb_background_color])
                        else:
                            rgb_background_color = None
                            hex_background_color = None
                        if text == 'Transfer from an overseas bank account':
                            pass

                        # Count the number of vertical lines intersecting with this span
                        num_vertical_lines = 0
                        for x1_ver, y1_ver, x2_ver, y2_ver in vertical_lines:
                            # y1_ver > y2_ver
                            if y2_ver <= y0 <= y1_ver or y2_ver <= y1 <= y1_ver:
                                num_vertical_lines += 1

                        if num_vertical_lines > 2:
                            pass

                        # Add data to extracted_data list
                        if not is_link_color:
                            extracted_data.append({
                                "page": page_num + 1,
                                "y_position": y_position,
                                "font_size": font_size,
                                "bold": is_bold,
                                "italic": is_italic,
                                "rgb_background_color": rgb_background_color,
                                "hex_background_color": hex_background_color,
                                "text": text,
                                "link": 0,
                                "num_vertical_lines": num_vertical_lines
                            })
                        else:
                            extracted_data.append({
                                "page": page_num + 1,
                                "y_position": y_position,
                                "font_size": font_size,
                                "bold": is_bold,
                                "italic": is_italic,
                                "rgb_background_color": [0, 0, 255],
                                "hex_background_color": "#0000ff",
                                "text": text,
                                "link": 1,
                                "num_vertical_lines": num_vertical_lines
                            })

    # Convert all extracted data to a DataFrame
    df = pd.DataFrame(extracted_data)
    df['text'] = df['text'].str.replace('\xa0', ' ', regex=False)
    df = df.sort_values(by=["page", "y_position"]).reset_index(drop=True)
    return df


def processing_step(df: pd.DataFrame, classification_rules: pd.DataFrame) -> pd.DataFrame:
    for idx, row in df.iterrows():
        text = row["text"]
        font_size = row['font_size']
        is_bold = row["bold"]
        is_italic = row["italic"]
        style = "regular" if not is_bold and not is_italic else "bold" if is_bold else "italic"
        bg_color = row["hex_background_color"]
        num_vertical_lines = row['num_vertical_lines']
        if num_vertical_lines >= 3:
            might_be_table = True
        else:
            might_be_table = False

        classifier = classification_rules[(classification_rules["font_size"] == font_size) &
                                          (classification_rules["style"] == style)]

        if len(classifier) == 1:
            label = classifier['type'].item()
        else:
            if font_size == 10.5:
                label = "PrintLabel" if "Print" in text else "Code"
            elif font_size == 11.25:
                if style == "bold":
                    if "See also" in text:
                        label = "SeeAlso"
                    elif "Find out about" in text:
                        label = "FindOutAbout"
                    elif "Note" in text:
                        label = "Note"
                    elif "if " in text.lower():
                        label = "LogicalStatement"
                    elif "all" in text.lower():
                        label = "LogicalStatement"
                    elif "both" in text.lower():
                        label = "LogicalStatement"
                    elif "Example:" in text.split(' ')[0] or "Example" in text.split(' ')[0]:
                        label = "Example"
                    elif text.split(' ')[0].lower() == "table":
                        label = "TableTitle"
                    else:
                        label = "ImportantText"
                else:
                    # decide whether it is TableOfContentCardSummary, TableText, or ExampleText
                    # look at the most recent TableOfContentCard, {TableTitle, TableHeader}, or Example
                    # whichever had the largest index, then its corresponding child is the label
                    classifier = classifier[classifier["bg_color"] == bg_color]
                    if len(classifier) == 1:
                        label = classifier["type"].item()
                    else:
                        if text.split(' ')[0] in ["Example", "Example:"]:
                            label = "Example"
                        else:
                            indices = {}
                            if 'TableOfContentCard' in df['type'].values:
                                indices['TableOfContentCard'] = df[df['type'] == 'TableOfContentCard'].index[-1]
                            if any(df['type'].isin(['TableTitle', 'TableHeader'])):
                                indices['TableTitleOrHeader'] = max(
                                    df[df['type'].isin(['TableTitle', 'TableHeader'])].index
                                )
                            if 'Example' in df['type'].values:
                                indices['Example'] = df[df['type'] == 'Example'].index[-1]
                            if 'SubSection' in df['type'].values:
                                indices['SubSection'] = df[df['type'] == 'SubSection'].index[-1]

                            if indices:
                                most_recent_type = max(indices, key=lambda k: indices[k])
                                if most_recent_type == "TableOfContentCard":
                                    label = "TableOfContentCardSummary"
                                elif most_recent_type == "TableTitleOrHeader":
                                    # is table completely contained in Example or not?
                                    label = "TableText"
                                elif most_recent_type == "Example":
                                    label = "ExampleText"
                                elif most_recent_type == "SubSection":
                                    label = "Text"
                                else:
                                    raise NotImplementedError
                            else:
                                raise NotImplementedError
            elif font_size == 12.0:
                classifier = classifier[classifier["bg_color"] == bg_color]
                if len(classifier) == 1:
                    label = classifier["type"].item()
                else:
                    up_to_idx_df = df.loc[:idx - 1]
                    table_df = up_to_idx_df[up_to_idx_df['type'] == "TableTitle"]
                    if len(table_df) > 0:
                        table_title_idx = table_df.index[-1]
                    else:
                        table_title_idx = None
                    x_section_df = up_to_idx_df[up_to_idx_df['type'].isin(["Section", "SubSection",
                                                                           "SubSubSection", "SubSubSubSection"])]
                    if len(x_section_df) > 0:
                        x_section_idx = x_section_df.index[-1]
                    else:
                        x_section_idx = None

                    if not table_title_idx and not x_section_idx:
                        raise NotImplementedError
                    elif not table_title_idx and x_section_idx:
                        label = "SubSubSubSubSection"
                    elif table_title_idx and not x_section_idx:
                        label = "TableHeader"
                    else:
                        if table_title_idx > x_section_idx:
                            label = "TableHeader"
                        else:
                            label = "SubSubSubSubSection"
            elif font_size == 13.5:
                classifier = classifier[classifier["bg_color"] == bg_color]
                if len(classifier) == 1:
                    label = classifier["type"].item()
                else:
                    # if start with Table or its immediate previous is ExampleTableTitle then it is ExampleTableTitle
                    is_previous_type_example_table_title = df.loc[idx - 1]['type'] == "ExampleTableTitle"
                    if (text.split(' ')[0] == "Table" and "ExampleTableTitle" in classifier[
                        "type"].values) or is_previous_type_example_table_title:
                        label = "ExampleTableTitle"
                    else:
                        is_previous_type_example = df.loc[idx - 1]['type'] == "Example"
                        if text.split(' ')[0] in ["Example", "Example:"] or is_previous_type_example:
                            label = "Example"
                        else:
                            df['text'] = df['text'].astype('string').fillna('')

                            # Create the boolean mask
                            # List of strings written in capital letters by default
                            default_capitalized = ["January", "February", "March", "April", "May", "June",
                                                   "July", "August", "September", "October", "November", "December"]
                            first_word = df['text'].str.split().str[0]
                            boolean_mask = df['text'].str[0].str.isupper() & ~first_word.isin(default_capitalized)
                            # boolean_mask = df['text'].str[0].str.isupper()
                            next_start_row = df.loc[idx + 1:].loc[boolean_mask].iloc[0]

                            # if next item is table header, then it is table tile
                            if next_start_row["font_size"] == 12.0:
                                label = "TableTitle"
                            elif next_start_row["font_size"] in [11.25, 13.5, 15.0]:
                                # if next item is paragraph, then it is sub-sub-sub section
                                label = "SubSubSubSection"
                            else:
                                raise NotImplementedError
            elif font_size == 15.0 and style == "bold":
                if style == "bold":
                    if bg_color in ["#f5f5f5", '#ff0000']:
                        # if start with Example or its immediate previous line is example
                        is_previous_type_example = df.loc[idx - 1]['type'] == "Example"
                        if text.split(' ')[0] in ["Example", "Example:"] or is_previous_type_example:
                            label = "Example"
                        else:
                            label = "TableOfContentCard"
                    elif bg_color == "#ffffff":
                        label = "SubSubSection"
                    else:
                        raise NotImplementedError
                else:
                    raise NotImplementedError
            elif font_size == 18.0:
                classifier = classifier[classifier["bg_color"] == bg_color]
                if len(classifier) == 1:
                    label = classifier["type"].item()
                else:
                    label = 'SubSection'
            elif font_size == 10.13:
                label = "Text"
            else:
                pass
                raise NotImplementedError

        df.loc[idx, 'type'] = label
        df.loc[idx, 'might_be_table'] = might_be_table

        # Apply the extended logic for the specific row
        if df.loc[idx, 'type'] == "TableText" and not df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "Text"
        elif df.loc[idx, 'type'] == "TableOfContentCardSummary" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableText"
        elif df.loc[idx, 'type'] == "Text" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableText"
        elif df.loc[idx, 'type'] == "FormulaText" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableText"
        elif df.loc[idx, 'type'] == "ExampleText" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableText"
        elif df.loc[idx, 'type'] == "ImportantText" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableText"
        elif df.loc[idx, 'type'] == "SubSubSubSection" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableHeader"
        elif df.loc[idx, 'type'] == "SubSubSubSubSection" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableHeader"
        elif df.loc[idx, 'type'] == "Example" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableHeader"
        elif df.loc[idx, 'type'] == "NoteBlock" and df.loc[idx, 'might_be_table']:
            df.loc[idx, 'type'] = "TableTitle"
    # table fixes
    # df.loc[(df['type'] == "TableText") & (df['might_be_table'] == False), 'type'] = "Text"
    # df.loc[(df['type'] == "TableOfContentCardSummary") & (df['might_be_table'] == True), 'type'] = "TableText"
    # df.loc[(df['type'] == "Text") & (df['might_be_table'] == True), 'type'] = "TableText"
    # df.loc[(df['type'] == "FormulaText") & (df['might_be_table'] == True), 'type'] = "TableText"
    # df.loc[(df['type'] == "ExampleText") & (df['might_be_table'] == True), 'type'] = "TableText"
    # df.loc[(df['type'] == "ImportantText") & (df['might_be_table'] == True), 'type'] = "TableText"
    # df.loc[(df['type'] == "SubSubSubSection") & (df['might_be_table'] == True), 'type'] = "TableHeader"
    # df.loc[(df['type'] == "SubSubSubSubSection") & (df['might_be_table'] == True), 'type'] = "TableHeader"
    # df.loc[(df['type'] == "Example") & (df['might_be_table'] == True), 'type'] = "TableHeader"
    # df.loc[(df['type'] == "NoteBlock") & (df['might_be_table'] == True), 'type'] = "TableTitle"

    return df


def postprocessing_step(data_df: pd.DataFrame) -> pd.DataFrame:
    processed_df = {
        "id": [str(uuid.uuid4())],
        "page": [data_df.iloc[0]['page']],
        "type": [data_df.iloc[0]['type']],
        "text": [data_df.iloc[0]['text']]
    }

    # Iterate over the rows of the dataframe
    for i in range(1, len(data_df)):
        previous_row = data_df.iloc[i - 1]
        current_row = data_df.iloc[i]

        if current_row['text'] == "2020–21 and improved the asset both before and":
            pass

        if len(current_row['text']) == 0:
            continue

        if len(current_row['text']) == 1 and current_row['font_size'] != 15.0:
            processed_df["text"][-1] += f" {current_row['text']}"
            continue

        if current_row["type"] == previous_row['type'] and \
                (current_row["text"][0].islower() or current_row["text"][0] == "(" or current_row["text"][0].isdigit()):
            processed_df["text"][-1] += f" {current_row['text']}"
        else:
            processed_df["id"].append(str(uuid.uuid4()))
            processed_df["page"].append(current_row["page"])
            processed_df["type"].append(current_row["type"])
            processed_df["text"].append(current_row["text"])
    processed_df = pd.DataFrame.from_dict(data=processed_df)
    return processed_df


def get_relationship_type(node_label: str) -> str:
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
        parent = section_df_restricted[section_df_restricted["type"] == "NoteBlockText"].iloc[-1]
        parent_id = parent["id"]
    else:
        raise NotImplementedError

    return parent_id


def delete_existing_graph(driver: Driver) -> None:
    """
    Delete all nodes and relationships in the graph.
    Parameters
    ----------
    driver : Driver
        The Neo4j driver instance used to connect to the database.
    Returns
    -------
    None
    """
    with driver.session() as session:
        # Delete all nodes and relationships in the graph
        session.run("MATCH (n) DETACH DELETE n")
        print("Existing graph has been deleted.")


def add_knowledge_graph_to_neo4j_apoc(kg: nx.Graph, driver: GraphDatabase.driver, database_name: str = "neo4j") -> Dict:
    """
    Efficiently imports a NetworkX graph into Neo4j using batch processing and optimized Cypher queries.
    Args:
        kg: NetworkX graph with UUID nodes and edges
        driver: Neo4j driver instance
        database_name: Name of the Neo4j database
    Returns:
        Dict with timing statistics
    """
    start_time = time.time()
    stats = {}

    # Configuration
    BATCH_SIZE = 5_000  # Optimal batch size for Neo4j

    def create_node_batch_query(node_batch: List[Tuple]):
        # Using UNWIND for better performance with batches
        query = """
        UNWIND $nodes AS node
        MERGE (n:Node {id: node.id})
        SET n = node.properties
        WITH n, node.labels AS labels
        CALL apoc.create.addLabels(n, labels) YIELD node
        RETURN count(*)
        """
        return query

    def create_relationship_batch_query(rel_batch: List[Tuple]):
        # Using UNWIND for better performance with batches
        query = """
        UNWIND $relationships AS rel
        MATCH (source:Node {id: rel.source})
        MATCH (target:Node {id: rel.target})
        CALL apoc.merge.relationship(source, rel.type, {id: rel.id}, {}, target) YIELD rel as created
        RETURN count(*)
        """
        return query

    # Process nodes
    node_creation_start = time.time()

    with driver.session(database=database_name) as session:
        # Create indexes for better performance
        session.run("CREATE INDEX node_id IF NOT EXISTS FOR (n:Node) ON (n.id)")

        # Process nodes in batches
        nodes_data = []
        for node_id in kg.nodes():
            node_data = kg.nodes[node_id]
            labels = [node_data.get('label', 'Node')]  # Get label or use 'Node' as default
            properties = {k: v for k, v in node_data.items() if k != 'label'}
            properties['id'] = str(node_id)  # Ensure ID is string

            nodes_data.append({
                'id': str(node_id),
                'properties': properties,
                'labels': labels
            })

            if len(nodes_data) >= BATCH_SIZE:
                session.execute_write(
                    lambda tx: tx.run(create_node_batch_query(nodes_data),
                                      nodes=nodes_data)
                )
                nodes_data = []

        # Process remaining nodes
        if nodes_data:
            session.execute_write(
                lambda tx: tx.run(create_node_batch_query(nodes_data),
                                  nodes=nodes_data)
            )

    node_creation_time = time.time() - node_creation_start
    stats['node_creation_time'] = node_creation_time

    # Process relationships
    rel_creation_start = time.time()

    with driver.session(database=database_name) as session:
        # Process relationships in batches
        rels_data = []
        for source, target, edge_data in kg.edges(data=True):
            rel_data = {
                'id': str(edge_data.get('id', uuid.uuid4())),
                'source': str(source),
                'target': str(target),
                'type': edge_data.get('relationship_type', 'RELATED_TO')
            }
            rels_data.append(rel_data)

            if len(rels_data) >= BATCH_SIZE:
                session.execute_write(
                    lambda tx: tx.run(create_relationship_batch_query(rels_data),
                                      relationships=rels_data)
                )
                rels_data = []

        # Process remaining relationships
        if rels_data:
            session.execute_write(
                lambda tx: tx.run(create_relationship_batch_query(rels_data),
                                  relationships=rels_data)
            )

    rel_creation_time = time.time() - rel_creation_start
    stats['relationship_creation_time'] = rel_creation_time

    total_time = time.time() - start_time
    stats['total_time'] = total_time

    print(f"""
        Import Statistics:
        -----------------
        Nodes Creation Time: {node_creation_time:.2f} seconds
        Relationships Creation Time: {rel_creation_time:.2f} seconds
        Total Time: {total_time:.2f} seconds
        Nodes Processed: {kg.number_of_nodes()}
        Relationships Processed: {kg.number_of_edges()}
    """)

    return stats


def add_knowledge_graph_to_neo4j(kg: nx.Graph, driver: GraphDatabase.driver, database_name: str = "neo4j") -> Dict:
    """
    Efficiently imports a NetworkX graph into Neo4j using batch processing and optimized Cypher queries.
    Args:
        kg: NetworkX graph with UUID nodes and edges
        driver: Neo4j driver instance
        database_name: Name of the Neo4j database
    Returns:
        Dict with timing statistics
    """
    start_time = time.time()
    stats = {}

    # Configuration
    BATCH_SIZE = 20_000  # Optimal batch size for Neo4j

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

    with driver.session(database=database_name) as session:

        # Group nodes by label for batch processing
        nodes_by_label = {}
        for node_id in kg.nodes():
            node_data = kg.nodes[node_id]
            label = node_data.get('label', 'Node')
            if label not in nodes_by_label:
                nodes_by_label[label] = []

            properties = {k: v for k, v in node_data.items() if k != 'label'}
            properties['id'] = str(node_id)

            nodes_by_label[label].append({
                'id': str(node_id),
                'properties': properties
            })

        # Process nodes by label in batches
        for label, nodes in nodes_by_label.items():
            query = create_node_batch_query().replace('${label}', label)

            for i in range(0, len(nodes), BATCH_SIZE):
                batch = nodes[i:i + BATCH_SIZE]

                try:
                    s = time.time()
                    session.execute_write(
                        lambda tx: tx.run(query, nodes=batch)
                    )
                    e = time.time()
                    print(f'[*] {len(batch)} {label} nodes added: {(e - s):.1f}')
                except Exception as e:
                    print(f"Error processing node batch: {e}")
                    continue

    node_creation_time = time.time() - node_creation_start
    stats['node_creation_time'] = node_creation_time

    # Process relationships
    rel_creation_start = time.time()

    with driver.session(database=database_name) as session:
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

            for i in range(0, len(rels), BATCH_SIZE):
                batch = rels[i:i + BATCH_SIZE]
                try:
                    s = time.time()
                    session.execute_write(
                        lambda tx: tx.run(query, relationships=batch)
                    )
                    e = time.time()
                    print(f'[*] {len(batch)} {rel_type} edges added: {(e - s):.1f}')
                except Exception as e:
                    print(f"Error processing relationship batch: {e}")
                    continue

    rel_creation_time = time.time() - rel_creation_start
    stats['relationship_creation_time'] = rel_creation_time

    total_time = time.time() - start_time
    stats['total_time'] = total_time

    print(f"""
        Import Statistics:
        -----------------
        Nodes Creation Time: {node_creation_time:.2f} seconds
        Relationships Creation Time: {rel_creation_time:.2f} seconds
        Total Time: {total_time:.2f} seconds
        Nodes Processed: {kg.number_of_nodes()}
        Relationships Processed: {kg.number_of_edges()}
    """)

    return stats

def add_next_content_edges(KG: nx.DiGraph, document_KG: nx.DiGraph, parent_label: str):
    parent_nodes = [node for node, attr in document_KG.nodes(data=True) if attr.get("label") == parent_label]
    sorted_parent_nodes = sorted(parent_nodes, key=lambda node: document_KG.nodes[node]["order"])
    for parent_node in sorted_parent_nodes:
        content_nodes = [
            node for node in document_KG.predecessors(parent_node)
            if document_KG.nodes[node].get("label") in ["TableTitle", "TableHeader", "TableText",
                                                        "Example", "ExampleText", "Text", "ImportantText",
                                                        "LogicalStatement", "Note", "ReferenceText", "LinkText",
                                                        "SeeAlso", "FindOutAbout"]
        ]
        sorted_content_nodes = sorted(content_nodes, key=lambda node: document_KG.nodes[node]["order"])
        for i in range(len(sorted_content_nodes) - 1):
            KG.add_edge(sorted_content_nodes[i], sorted_content_nodes[i + 1], relationship_type="NEXT_CONTENT")
    return KG

def load_csv_to_neo4j(driver, node_file='nodes.csv', edge_file='edges.csv', database_name="neo4j"):
    """
    Loads nodes and edges from CSV files into Neo4j with Cypher queries.
    Measures the time taken to complete the import process.
    :param driver: Neo4j driver
    :param node_file: Path to the CSV file containing nodes
    :param edge_file: Path to the CSV file containing edges
    :param database_name: The name of the Neo4j database
    """
    start_time = time.time()

    with driver.session(database=database_name) as session:
        # Ensure that necessary indexes are created for efficient querying
        session.run("CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR ()-[r:RELATES_TO]->() ON (r.id)")

        # Import nodes from CSV
        node_query = """
        LOAD CSV WITH HEADERS FROM 'file:///path/to/{}' AS row
        CREATE (n:Node {id: row.id, label: row.label, text: row.text})
        """.format(node_file)

        # Import edges from CSV
        edge_query = """
        LOAD CSV WITH HEADERS FROM 'file:///path/to/{}' AS row
        MATCH (a:Node {id: row.source}), (b:Node {id: row.target})
        CREATE (a)-[:RELATES_TO {relationship_type: row.relationship_type}]->(b)
        """.format(edge_file)

        # Execute the queries
        session.run(node_query)
        session.run(edge_query)

    total_time = time.time() - start_time
    print(f"CSV data imported into Neo4j in {total_time:.2f} seconds.")


def export_to_csv(kg, node_file='nodes.csv', edge_file='edges.csv'):
    # Convert nodes to DataFrame
    nodes_data = []
    for node_id, attributes in kg.nodes(data=True):
        label = attributes.get('label', 'Unknown')  # Default to 'Unknown' if no label
        text = attributes.get('text', '')
        nodes_data.append({'id': node_id, 'label': label, 'text': text})

    nodes_df = pd.DataFrame(nodes_data)
    nodes_df.to_csv(node_file, index=False)

    # Convert edges to DataFrame
    edges_data = []
    for source, target, attributes in kg.edges(data=True):
        relationship_type = attributes.get('relationship_type', 'RELATES_TO')  # Default type
        edges_data.append({'source': source, 'target': target, 'relationship_type': relationship_type})

    edges_df = pd.DataFrame(edges_data)
    edges_df.to_csv(edge_file, index=False)


def main():
    # file_path = os.path.join(ROOT_PROJECT_PATH,
    #                          "local_storage/ATO/Businesses and organisations/Assets and property",
    #                          "property_Web_184b2878-2f88-4d62-b42c-c1bb1b5f08a0.pdf")
    # file_path = os.path.join(ROOT_PROJECT_PATH,
    #                          "local_storage/ATO/Businesses and organisations/Assets and property",
    #                          "assets_and_property_Web_e0e1bdc0-7d81-4cfb-b72d-9a72fdb33b2a.pdf")

    # initializing the Knowledge Graph KG

    have_error = [
        'non_commercial_losses_Web_a6a44d2e-7041-4d0d-9c55-335d0e7da61f.pdf',
        'debt_and_equity_tests_guide_to_the_debt_and_equity_tests_Web_eae2ed53-2cc2-4b2c-9f4d-10da664b7e7a.pdf',
        'gst_for_government_Web_d15153f2-61bf-4f78-8c02-8c3382079a08.pdf',
        # 'large_business_Web_a8aafdda-040d-41fc-86c9-520c4eec1fe9.pdf',
        'privately_owned_and_wealthy_groups_Web_f355c707-7895-43b0-a050-1a3e44ed56b0.pdf',
        'taxation_of_financial_arrangements_tofa_Web_4951b768-263b-4558-9a12-207966d9690b.pdf',
        # 'terms_we_use_Web_4d4f7270-9e86-4b34-abfb-cfd8a9e6c7de.pdf',
        'support_for_individuals_and_employees_Web_78e1b1df-c952-4cf1-b0ee-2009f9b473d8.pdf',
        'excise_equivalent_goods_imports_Web_a04fbc62-c7cd-4342-90ba-a08cd9b59214.pdf',
        'payg_withholding_Web_0301fa63-0661-45f7-b2f3-857b59686672.pdf',
        # 'single_touch_payroll_Web_9e8a6a9e-7a55-456b-8bd4-ff06ea9a2694.pdf',
        # 'Multinationals_Web_5aa45cbe-ef4a-409f-bc87-702b3a3c341a.pdf',
        # 'international_tax_for_business_Web_3849cd8f-199f-491f-aa80-5550104dd938.pdf',
        # 'gifts_and_fundraising_Web_6ac62a70-46d8-4752-88d3-28c81bd264f3.pdf',
        # 'reporting_requirements_to_self_assess_income_tax_exemption_Web_cfa0dc20-a3aa-485c-b888-ce25dfef250a.pdf',
        # 'agent_nomination_Web_d7eb829d-208e-41e3-ab03-3b097f3e124a.pdf',
        'how_to_pay_Web_7f191003-cf2d-4124-bcf3-20de29f1df4e.pdf',
        # 'paying_the_ato_Web_fe8e0a8d-144c-4063-b156-8dcb8d9d16d2.pdf',
        # 'preparing_lodging_and_paying_Web_b305a58d-3439-4ec3-b482-1b8409ba18b1.pdf',
        # 'reports_and_returns_Web_46cb7702-aef5-45f6-8a16-f2e1b08c86b8.pdf',
        # 'starting_registering_or_closing_a_business_Web_b39e5690-1e2a-4555-b42d-8805d5ea5a7e.pdf',
        # 'starting_your_own_business_Web_cc3f5eaa-8367-4481-a889-5a6ab9b2c419.pdf',
        # 'paying_super_contributions_Web_1cca4d23-4e4a-4642-96f8-eb229b882fb3.pdf',
        # 'super_for_employers_Web_29911c0d-afd4-473b-83f1-1b7a326c4b38.pdf',
        'super_guarantee_employer_obligations_online_course_Web_caf9ece9-d608-4ce9-8745-7cb545762f0d.pdf',
        # 'compliance_Web_7f0ef95a-5519-4fa2-b81d-132a08236baf.pdf',
        # 'trust_reimbursement_agreements_Web_26f8781e-8095-487b-9082-a1da599d4d27.pdf',
        'einvoicing_Web_cffc49f0-799d-4d80-aab1-ab924ce12865.pdf',
        # 'deductions_you_can_claim_Web_9eab54d3-6618-4bd4-aa96-a0c9fe7b130c.pdf',
        'jobs_and_employment_types_Web_c4810e59-226e-482f-a427-e3f856e5e59a.pdf',
        'private_health_insurance_rebate_Web_e0e9fe64-117a-4024-b3d9-770218d1d67f.pdf',
        # 'how_to_pay_Web_7f191003-cf2d-4124-bcf3-20de29f1df4e-2.pdf',
        'interest_we_charge_Web_e9831e49-6970-402a-8e94-9579159cc428.pdf',
        # 'apply_for_a_tfn_Web_b766688c-c23c-4d39-aa06-b833ad34ee8a.pdf',
        '2024_Web_a3b21b8d-6853-44e0-8ed8-5a9fd9c9fb4e.pdf',
        # 'your_tax_return_Web_f9693a0f-35d4-4a60-912a-61913daaac0f.pdf'
    ]
    KG = nx.DiGraph()
    ATO_dir = os.path.join(ROOT_PROJECT_PATH, "data/ATO")
    for directory in os.listdir(ATO_dir):
        dir_path = os.path.join(ATO_dir, directory)
        if not os.path.isdir(dir_path):
            continue

        # ============ Category ===============
        category = directory
        category_id = str(uuid.uuid4())
        KG.add_node(category_id, label="Category", text=category)
        print(f'================ CATEGORY: {category} ================')

        for subdirectory in sorted(os.listdir(dir_path)):
            sub_dir_path = os.path.join(dir_path, subdirectory)
            if not os.path.isdir(sub_dir_path):
                continue

            # ============ SubCategory ===============
            sub_category = subdirectory
            sub_category_id = str(uuid.uuid4())
            KG.add_node(sub_category_id, label="SubCategory", text=sub_category)
            KG.add_edge(sub_category_id, category_id, relationship_type="IS_SUB_CATEGORY_OF")
            print(f'================ SUB-CATEGORY: {sub_category} ================')

            for file in sorted(os.listdir(sub_dir_path)):
                file_path = os.path.join(sub_dir_path, file)
                if not os.path.isfile(file_path):
                    continue
                # document path
                file_path = os.path.join(ATO_dir, directory, subdirectory, file)
                if file_path.split('.')[-1] != 'pdf':
                    continue
                # if file not in have_error:
                #     continue
                if file.split('.')[0] in [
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
                    continue
                # if file.split('.')[0] not in ["international_tax_for_business_Web_3849cd8f-199f-491f-aa80-5550104dd938"]:
                #     continue
                # ============ Document ===============
                document = file.split('.')[0]
                document_id = str(uuid.uuid4())
                KG.add_node(document_id, label="Document", text=document)
                KG.add_edge(document_id, sub_category_id, relationship_type="IS_DOCUMENT_OF")

                print(f'================ DOCUMENT: {document} ================')

                # Extract font sizes and links
                data_df = preprocessing_step(file_path)
                data_df = processing_step(df=data_df, classification_rules=CLASSIFICATION_RULES)
                processed_df = postprocessing_step(data_df=data_df)

                # graph
                section_indices = processed_df[processed_df['type'] == 'Section'].index.tolist()
                section_indices.append(len(processed_df))
                section_dfs = {}
                for i in range(len(section_indices) - 1):
                    start_idx = section_indices[i]
                    end_idx = section_indices[i + 1]  # Use the text of the Section as the key
                    section_dfs[i + 1] = processed_df.iloc[start_idx:end_idx]

                # initialize the knowledge graph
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
                for section_idx in sorted(section_dfs.keys()):
                    print(section_idx)
                    section_df = section_dfs[section_idx]
                    parent_id = None
                    for row_number, (row_idx, row) in enumerate(section_df.iterrows()):
                        if row["type"] == "PrintLabel":
                            continue

                        # adding the node
                        node_id = row["id"]
                        node_attributes = {
                            "label": row["type"],
                            "text": row["text"],
                            "page": row["page"],
                            "order": row_idx
                        }
                        KG.add_node(node_id, **node_attributes)
                        if row["type"] == "Section":
                            parent_id = node_id
                        else:
                            # deciding relationship type
                            relationship_type = get_relationship_type(node_label=row["type"])

                            # deciding the parent
                            if row['text'] == "Balance" and row['page'] == 33 and row_number == 37:
                                pass
                            try:
                                parent_id = get_parent_id(section_df=section_df,
                                                          node_label=row["type"],
                                                          row_number=row_number)
                            except Exception as e:
                                pass
                                raise ValueError

                            # connecting to parent
                            KG.add_edge(u_of_edge=node_id, v_of_edge=parent_id, relationship_type=relationship_type)

                # ingest intra-section order edges
                document_KG = KG.subgraph(processed_df["id"].to_list()).copy()
                # NEXT_SECTION
                section_nodes = [node for node, attr in document_KG.nodes(data=True) if
                                 attr.get("label") == "Section"]
                sorted_sections = sorted(section_nodes, key=lambda node: document_KG.nodes[node]["order"])
                for i in range(len(sorted_sections) - 1):
                    KG.add_edge(sorted_sections[i], sorted_sections[i + 1], relationship_type="NEXT_SECTION")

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
                # break
            # break
    print("======== Knowledge Graph created successfully.========")
    print("len(KG.nodes): ", len(KG.nodes))
    print("len(KG.edges): ", len(KG.edges))


if __name__ == "__main__":
    main()
