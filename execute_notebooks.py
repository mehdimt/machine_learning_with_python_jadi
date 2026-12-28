from pathlib import Path
import json
import time
import nbformat
from nbclient import NotebookClient

results = []
paths = sorted(Path(".").glob("ML0101EN-*.ipynb"))
assert len(paths) == 13, f"Expected 13 notebooks, found {len(paths)}"
for path in paths:
    start = time.monotonic()
    result = {"notebook": path.name}
    try:
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata":{"path":str(path.parent.resolve())}}).execute()
        result["status"] = "passed"
    except Exception as exc:
        result.update(status="failed", error=str(exc)[-4000:])
    result["seconds"] = round(time.monotonic()-start, 2)
    results.append(result)
    print(json.dumps(result), flush=True)
    Path("notebook-results.json").write_text(json.dumps(results, indent=2))
raise SystemExit(int(any(r["status"] != "passed" for r in results)))
