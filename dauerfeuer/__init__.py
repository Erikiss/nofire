"""Dauerfeuer: dense query/key neurons under a firing-rate cap.

The package is organised so that every GPU run is a single resumable command
(``python -m dauerfeuer <command> --config <yaml> --out <dir>``) that writes compact
result files, and the analysis is rebuilt from those files without a GPU.
"""

__version__ = "0.1.0"
