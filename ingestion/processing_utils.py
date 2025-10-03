import math
import uuid
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mode
import fitz
import cv2
from PIL import Image
import matplotlib.colors as mcolors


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
CLASSIFICATION_RULES_DF = pd.DataFrame.from_records(data=CLASSIFICATION_RULES)


def load_document(
        document_pdf_path: str,
        logger: Any
) -> fitz.Document:
    logger.debug("Loading the the document...")
    doc = fitz.open(document_pdf_path)
    return doc


def preprocessing_step(
        doc: fitz.Document,
        logger: Any
) -> pd.DataFrame:
    logger.debug("Preprocessing the the document...")
    # RGB color of the links for the link detection
    LINK_COLOR_RGB = (65024, 14336, 17408)
    VERTICAL_ANGLE_MIN = 85
    VERTICAL_ANGLE_MAX = 95
    MINIMUM_VERTICAL_LINE_LENGTH = 50
    CANNY_THRESHOLD_1 = 5
    CANNY_THRESHOLD_2 = 25
    CANNY_APERTURE_SIZE = 3
    HOUGH_RHO = 1
    HOUGH_THETA = np.pi / 180
    HOUGH_THRESHOLD = 20
    HOUGH_LINE_LENGTH_MIN = 1
    HOUGH_LINE_GAP_MAX = 5
    PI2DEGREES = 180

    # initializing the list to store all extracted data for creating preprocessed dataframe
    extracted_data = []

    # iterating through each page in the PDF doc
    logger.debug("Iterating over pages of the document...")
    for page_num, page in enumerate(doc):
        # converting the document page into an image
        logger.debug("Converting the page to an image...")
        pix = page.get_pixmap(alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img_array = np.array(img)

        # preprocessing the page image: transforming to grayscale image and applying the Canny edge detection
        logger.debug("Preprocessing the image for vertical lines detection...")
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=CANNY_THRESHOLD_1,
                          threshold2=CANNY_THRESHOLD_2,
                          apertureSize=CANNY_APERTURE_SIZE)

        # applying the Hough transform to detect straight lines in the page (this will be used in detecting tables)
        logger.debug("Applying the Hough transform to the preprocessed image to detect straight lines...")
        lines = cv2.HoughLinesP(edges,
                                rho=HOUGH_RHO,
                                theta=HOUGH_THETA,
                                threshold=HOUGH_THRESHOLD,
                                minLineLength=HOUGH_LINE_LENGTH_MIN,
                                maxLineGap=HOUGH_LINE_GAP_MAX)

        # extracting vertical lines from all straight lines
        logger.debug("Extracting vertical lines of the page...")
        vertical_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(abs(y2 - y1), abs(x2 - x1)) * (PI2DEGREES / np.pi)

                # Filter lines close to vertical (within a small angle range)
                if VERTICAL_ANGLE_MIN < angle < VERTICAL_ANGLE_MAX:  # Allow 5 degrees tolerance from vertical
                    # Filter by minimum length
                    length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                    if length >= MINIMUM_VERTICAL_LINE_LENGTH:
                        vertical_lines.append((x1, y1, x2, y2))

        # extracting text blocks and metadata
        blocks = page.get_text("dict")['blocks']

        # extracting text spans with styles, font sizes, and absolute positions
        logger.debug("Iterating over text blocks of the text...")
        for block in blocks:
            # only considering blocks that have lines of text in them
            if 'lines' in block:
                # iterating over lines of each block
                for line in block['lines']:
                    for span in line['spans']:
                        # extracting text metadata as text features
                        text = span['text'].strip()
                        font_size = round(span['size'], 2)
                        font_color = span.get('color', 0)
                        y_position = round(span['bbox'][1], 2)
                        red = int((font_color >> 16) & 0xff * 255)
                        green = int((font_color >> 8) & 0xff * 255)
                        blue = int(font_color & 0xff * 255)
                        color_rgb = (red, green, blue)
                        font_name = span['font'].lower()
                        is_bold = "bold" in font_name
                        is_italic = "italic" in font_name or "oblique" in font_name

                        # extracting the bounding box that contains the text
                        bbox = [int(coord) for coord in span['bbox']]
                        x0, y0, x1, y1 = bbox

                        # extracting the background color of the text
                        cropped = img_array[y0:y1, x0:x1]
                        if cropped.size > 0:
                            # Reshape cropped to isolate the color channels
                            rgb_background_color = mode(cropped, axis=(0, 1)).mode
                            hex_background_color = mcolors.to_hex([c / 255 for c in rgb_background_color])
                        else:
                            rgb_background_color = None
                            hex_background_color = None

                        # counting the number of vertical lines that crosses the text position
                        num_vertical_lines = 0
                        for x1_ver, y1_ver, x2_ver, y2_ver in vertical_lines:
                            if y2_ver <= y0 <= y1_ver or y2_ver <= y1 <= y1_ver:
                                num_vertical_lines += 1

                        # deciding whether the text is a link or not
                        is_link_color = color_rgb == LINK_COLOR_RGB
                        if is_link_color:
                            rgb_background_color = [0, 0, 255]
                            hex_background_color = "#0000ff"
                            link = 1
                        else:
                            link = 0

                        # adding the extracted text data to extracted_data
                        extracted_data.append({
                            "page": page_num + 1,
                            "y_position": y_position,
                            "font_size": font_size,
                            "bold": is_bold,
                            "italic": is_italic,
                            "rgb_background_color": rgb_background_color,
                            "hex_background_color": hex_background_color,
                            "text": text,
                            "link": link,
                            "num_vertical_lines": num_vertical_lines
                        })

    # converting the extracted data of the doc to DataFrame
    df = pd.DataFrame(extracted_data)

    # replacing all `\xa0` with ' ' (space)
    df['text'] = df['text'].str.replace('\xa0', ' ', regex=False)

    # sorting by page and vertical position
    df = df.sort_values(by=["page", "y_position"]).reset_index(drop=True)
    logger.debug("Preprocessing is completed.")
    return df


def processing_step(
        doc_df: pd.DataFrame,
        logger: Any
) -> pd.DataFrame:
    logger.debug("Processing the document dataframe by classifying each line...")

    # iterating through lines of doc dataframe
    logger.debug("Iterating over lines of the preprocessed document...")
    for idx, row in doc_df.iterrows():
        # unpacking the info
        text = row["text"]
        font_size = row['font_size']
        bg_color = row["hex_background_color"]
        num_vertical_lines = row['num_vertical_lines']

        # deciding the style in {"bold", "italic}
        is_bold = row["bold"]
        is_italic = row["italic"]
        style = "regular" if not is_bold and not is_italic else "bold" if is_bold else "italic"

        # deciding whether the text might belong to a table or not (tables usually have more than 3 vertical lines)
        if num_vertical_lines >= 3:
            might_be_table = True
        else:
            might_be_table = False

        # restricting the classification rules to the font size and style of the text
        classifier = CLASSIFICATION_RULES_DF[(CLASSIFICATION_RULES_DF["font_size"] == font_size) &
                                             (CLASSIFICATION_RULES_DF["style"] == style)]

        # if there is only a single element left in the classifier, then the text type is matched:
        # (21.0, 'bold', 'Section')
        # (13.5, 'regular', 'SectionSummary')
        # (11.25, 'italic', 'ReferenceText')
        # (11.0, 'regular', 'NoteBlockText')
        # (10.5, 'bold', 'LinkButton')
        # (9.84, 'regular', 'Caption')
        # (9.03, 'regular', 'PrintLabel')
        # (9.0, 'bold', 'LastUpdate')
        # (9.0, 'regular', 'Date')
        if len(classifier) == 1:
            label = classifier['type'].item()
        else:
            # going deeper into the decision tree for classifying the text type
            if font_size == 10.13:
                label = "Text"
            elif font_size == 10.5 or font_size == 7.7:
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
                            if 'TableOfContentCard' in doc_df['type'].values:
                                indices['TableOfContentCard'] = doc_df[doc_df['type'] == 'TableOfContentCard'].index[-1]
                            if any(doc_df['type'].isin(['TableTitle', 'TableHeader'])):
                                indices['TableTitleOrHeader'] = max(
                                    doc_df[doc_df['type'].isin(['TableTitle', 'TableHeader'])].index
                                )
                            if 'Example' in doc_df['type'].values:
                                indices['Example'] = doc_df[doc_df['type'] == 'Example'].index[-1]
                            if 'SubSection' in doc_df['type'].values:
                                indices['SubSection'] = doc_df[doc_df['type'] == 'SubSection'].index[-1]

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
                    up_to_idx_df = doc_df.loc[:idx - 1]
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
                    is_previous_type_example_table_title = doc_df.loc[idx - 1]['type'] == "ExampleTableTitle"
                    if (text.split(' ')[0] == "Table" and "ExampleTableTitle" in classifier[
                        "type"].values) or is_previous_type_example_table_title:
                        label = "ExampleTableTitle"
                    else:
                        is_previous_type_example = doc_df.loc[idx - 1]['type'] == "Example"
                        if text.split(' ')[0] in ["Example", "Example:"] or is_previous_type_example:
                            label = "Example"
                        else:
                            doc_df['text'] = doc_df['text'].astype('string').fillna('')

                            # Create the boolean mask
                            # List of strings written in capital letters by default
                            default_capitalized = ["January", "February", "March", "April", "May", "June",
                                                   "July", "August", "September", "October", "November", "December"]
                            first_word = doc_df['text'].str.split().str[0]
                            boolean_mask = doc_df['text'].str[0].str.isupper() & ~first_word.isin(default_capitalized)
                            next_start_row = doc_df.loc[idx + 1:].loc[boolean_mask].iloc[0]

                            # if next item is table header, then it is table tile
                            if next_start_row["font_size"] == 12.0:
                                label = "TableTitle"
                            elif next_start_row["font_size"] in [11.25, 13.5, 15.0]:
                                # if next item is paragraph, then it is sub-sub-sub section
                                label = "SubSubSubSection"
                            else:
                                raise NotImplementedError
            elif font_size == 15.0:
                if style == "bold":
                    if bg_color in ["#f5f5f5", '#ff0000']:
                        # if start with Example or its immediate previous line is example
                        is_previous_type_example = doc_df.loc[idx - 1]['type'] == "Example"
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

            else:
                raise NotImplementedError

        doc_df.loc[idx, 'type'] = label
        doc_df.loc[idx, 'might_be_table'] = might_be_table

        # Apply the extended logic for the specific row
        if doc_df.loc[idx, 'type'] == "TableText" and not doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "Text"
        elif doc_df.loc[idx, 'type'] == "TableOfContentCardSummary" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableText"
        elif doc_df.loc[idx, 'type'] == "Text" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableText"
        elif doc_df.loc[idx, 'type'] == "FormulaText" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableText"
        elif doc_df.loc[idx, 'type'] == "ExampleText" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableText"
        elif doc_df.loc[idx, 'type'] == "ImportantText" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableText"
        elif doc_df.loc[idx, 'type'] == "SubSubSubSection" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableHeader"
        elif doc_df.loc[idx, 'type'] == "SubSubSubSubSection" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableHeader"
        elif doc_df.loc[idx, 'type'] == "Example" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableHeader"
        elif doc_df.loc[idx, 'type'] == "NoteBlock" and doc_df.loc[idx, 'might_be_table']:
            doc_df.loc[idx, 'type'] = "TableTitle"
    logger.debug("Classification processing is completed.")
    return doc_df


def postprocessing_step(doc_df: pd.DataFrame, logger: Any) -> pd.DataFrame:
    logger.debug("Postprocessing the classified document by merging lines of same type...")
    processed_df = {
        "id": [str(uuid.uuid4())],
        "page": [doc_df.iloc[0]['page']],
        "type": [doc_df.iloc[0]['type']],
        "text": [doc_df.iloc[0]['text']]
    }

    # Iterate over the rows of the dataframe
    for i in range(1, len(doc_df)):
        previous_row = doc_df.iloc[i - 1]
        current_row = doc_df.iloc[i]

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
    logger.debug("Postprocessing is completed.")
    return processed_df

