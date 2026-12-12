"""Compact CLI logs. Set CRAG_VERBOSE=1 for diagnostic node messages."""
import os


def log(message):
    if os.getenv('CRAG_VERBOSE', '0') == '1':
        print(message, flush=True)
