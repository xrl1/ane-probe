#!/usr/bin/env python3
"""Backward-compat shim: python ane_probe.py still works."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from ane_probe.__main__ import main

main()
