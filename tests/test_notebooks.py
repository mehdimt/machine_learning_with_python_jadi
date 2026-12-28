from pathlib import Path
import nbformat

def test_course_notebook_structure():
    paths = sorted(Path(__file__).resolve().parents[1].glob("ML0101EN-*.ipynb"))
    assert len(paths) >= 13
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
