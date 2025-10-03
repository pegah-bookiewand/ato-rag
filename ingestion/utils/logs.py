"""
This module contains the general logging utility functions.
"""
import logging
from typing import Any


def get_logger() -> Any:
    """
    Returns the logger.

    Returns
    -------
    logging
        The logger.
    """
    logging.basicConfig(
        format="[*] %(asctime)s - %(message)s",
        datefmt="%d-%b-%y %H:%M:%S",
        level=logging.INFO,
    )
    logger = logging.getLogger(__name__)
    return logger
