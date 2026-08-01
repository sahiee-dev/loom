"""Minimal end-to-end demo: run a single goal through the full pipeline and
print the generated code plus whether it passed its own smoke test.

    LOOM_BACKEND=ollama python examples/demo.py
"""

from loom.orchestrator import Loom

if __name__ == "__main__":
    loom = Loom()
    result = loom.run("Write a function that checks whether a string is a valid IPv4 address.")
    for subtask_id, info in result["subtasks"].items():
        print("---", subtask_id, "---")
        print(info["code"])
        print("passed:", info["verdict"]["approved"], "attempts:", info["attempts"])
