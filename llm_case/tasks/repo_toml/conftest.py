import os
import sys

# Make the vendored ``toml`` package importable when pytest runs with this
# directory as the working copy root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
