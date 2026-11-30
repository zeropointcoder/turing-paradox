import streamlit as st
import ast
import numpy as np
import inspect
import importlib
from sklearn.ensemble import RandomForestClassifier


# ML component using Python standard library as "training data"
class CodeIssueMLModel:
    def __init__(self):
        self.model = RandomForestClassifier()
        self.modules = ['os', 'math', 'random', 'collections']
        self._train_offline_model()

    def _extract_features(self, line: str):
        return [
            len(line),                          # line length
            line.count(' '),                    # spaces
            line.count('\t'),                   # tabs
            int(line.strip().endswith(':')),    # ends with colon
            sum(keyword in line for keyword in ['import','def','class','if','for','while','return','print'])
        ]

    def _get_library_lines(self):
        lines = []
        for mod_name in self.modules:
            try:
                mod = importlib.import_module(mod_name)
                for name, obj in inspect.getmembers(mod):
                    try:
                        src = inspect.getsource(obj)
                        lines.extend([l.strip() for l in src.splitlines() if l.strip()])
                    except:
                        continue
            except:
                continue
        return lines

    def _train_offline_model(self):
        lib_lines = self._get_library_lines()
        # Label all standard library lines as 0 (OK)
        X = np.array([self._extract_features(l) for l in lib_lines])
        y = np.zeros(len(X))
        self.model.fit(X, y)

    def predict(self, line: str):
        features = np.array(self._extract_features(line)).reshape(1, -1)
        # If prediction is 0 -> likely OK, 1 -> unusual line
        pred = self.model.predict(features)
        return int(pred[0] != 0)  # lines different from stdlib patterns are flagged


# Static analysis for syntax and unused imports
class CodeDebugger:
    def __init__(self, code: str):
        self.code = code
        self.errors = []

    def check_syntax(self):
        try:
            ast.parse(self.code)
            return True
        except SyntaxError as e:
            self.errors.append(f"SyntaxError: {e.msg} at line {e.lineno}")
            return False

    def check_unused_imports(self):
        lines = self.code.splitlines()
        imports = []
        used = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("import "):
                imports.append(stripped.replace("import ", "").split()[0])
            for imp in imports:
                if imp in stripped and not stripped.startswith("import"):
                    used.append(imp)
        unused = [i for i in imports if i not in used]
        for u in unused:
            self.errors.append(f"Unused import: {u}")

    def run_checks(self):
        self.errors.clear()
        self.check_syntax()
        self.check_unused_imports()
        return self.errors


# Streamlit interface combining ML and static analysis
class StreamlitInterface:
    def __init__(self):
        st.title("Python Code Debugging ML Assistant")
        self.code_input = st.text_area("Paste your Python code here:", height=300)
        if st.button("Run Debugger"):
            self.run_debugger()

    def run_debugger(self):
        debugger = CodeDebugger(self.code_input)
        static_results = debugger.run_checks()

        ml_model = CodeIssueMLModel()
        ml_results = []
        for i, line in enumerate(self.code_input.splitlines(), 1):
            if line.strip() and ml_model.predict(line):
                ml_results.append(f"ML Warning: Unusual pattern at line {i}: {line.strip()}")

        combined_results = static_results + ml_results
        if not combined_results:
            combined_results = ["No issues detected"]

        st.subheader("Debugger Output:")
        for res in combined_results:
            st.write(f"- {res}")


if __name__ == "__main__":
    StreamlitInterface()
