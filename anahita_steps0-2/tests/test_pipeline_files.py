"""The six files of the kickoff structure exist, compile, and 01/02 use the Step 0 stages.

No database needed: the files are only parsed, not run.
"""
import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
KICKOFF_FILES = ["01_extract.py", "02_clean.py", "03_landscape.py",
                 "04_present_score.py", "05_future_score.py", "06_quadrant.py"]


def imported_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names}


class TestKickoffStructure(unittest.TestCase):
    def test_files_exist_and_compile(self):
        for name in KICKOFF_FILES:
            path = SRC / name
            self.assertTrue(path.is_file(), name)
            compile(path.read_text(encoding="utf-8"), name, "exec")

    def test_every_file_says_what_it_is_for(self):
        for name in KICKOFF_FILES:
            docstring = ast.get_docstring(ast.parse((SRC / name).read_text(encoding="utf-8")))
            self.assertIn("kickoff", docstring, name)

    def test_extract_and_clean_use_the_step0_stages(self):
        self.assertTrue({"extract", "save_raw"} <= imported_names(SRC / "01_extract.py"))
        self.assertTrue({"clean", "load_raw"} <= imported_names(SRC / "02_clean.py"))

    def test_step0_script_has_both_stages(self):
        tree = ast.parse((SRC / "step0_build_dataset.py").read_text(encoding="utf-8"))
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"extract", "clean", "save_raw", "load_raw", "main"} <= functions)


if __name__ == "__main__":
    unittest.main()
