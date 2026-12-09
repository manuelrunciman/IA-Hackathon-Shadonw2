"""Extrae celdas de código de un notebook JSON sin ejecutarlas."""

import json
import sys
from pathlib import Path


notebook = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
source = "\n\n".join(
    f"# Celda {i}\n" + "".join(cell["source"])
    for i, cell in enumerate(notebook["cells"])
    if cell["cell_type"] == "code"
)
Path(sys.argv[2]).write_text(source + "\n", encoding="utf-8")
