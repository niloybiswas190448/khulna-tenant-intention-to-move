"""Repository-relative paths shared by all analysis scripts (no absolute paths anywhere)."""
import os, sys
CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
DATA = os.path.join(ROOT, 'data', 'Housing_Survey_Analysis_Ready.csv')
OUTPUTS = os.path.join(ROOT, 'outputs')
FIGURES = os.path.join(ROOT, 'figures')


def arg(i, default):
    """Command-line argument i if given, else the repository default."""
    return sys.argv[i] if len(sys.argv) > i else default
