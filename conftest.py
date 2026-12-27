"""Pytest configuration: ensures `engine` is importable when running from v2/."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
