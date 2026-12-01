"""Pytest session bootstrap ensuring torch loads before numpy/scipy on Windows."""

from __future__ import annotations

import torch  # noqa: F401
