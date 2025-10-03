import os
from collections import defaultdict
import uuid
import re
import time

import fitz
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import mode
from PIL import Image
import matplotlib.colors as mcolors

from paths import ROOT_PROJECT_PATH

CLASSIFICATION_RULES = [
    {'font_size': 21.0, 'style': 'bold', 'bg_color': 'X', 'type': 'Section'},
    {'font_size': 18.0, 'style': 'bold', 'bg_color': 'X', 'type': 'SubSection'},
    {'font_size': 15.0, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'SubSubSection'},
    {'font_size': 13.5, 'style': 'bold', 'bg_color': '#ffffff', 'type': 'SubSubSubSection'},
    {'font_size': 12.0, 'style': 'bold', 'bg_color': 'X', 'type': 'SubSubSubSubSection'},
]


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

        blocks = page.get_text("dict")['blocks']  # Extract text blocks and metadata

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
                    "link": link["uri"]
                })

        # Extract text spans with styles, font sizes, and absolute positions
        for block in blocks:
            if 'lines' in block:  # Ensure this block has lines of text
                for line in block['lines']:
                    for span in line['spans']:  # Each span contains the text and styles
                        text = span['text'].strip()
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
                                "link": 0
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
                                "link": 1
                            })

    # Convert all extracted data to a DataFrame
    df = pd.DataFrame(extracted_data)
    df['text'] = df['text'].str.replace('\xa0', ' ', regex=False)
    df = df.sort_values(by=["page", "y_position"]).reset_index(drop=True)
    return df

