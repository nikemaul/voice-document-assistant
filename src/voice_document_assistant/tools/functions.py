import functools
import json
import os
from pathlib import Path

from liteparse import LiteParse

DIRS_TO_AVOID = {
    ".venv",
    "__pycache__",
    "node_modules",
    ".ruff_cache",
    ".pytest_cache",
    "dist",
    "bin",
}


@functools.lru_cache(maxsize=1)
def get_liteparse() -> LiteParse:
    return LiteParse()


def parse_file(file_path: str, return_json: bool = False) -> str:
    parser = get_liteparse()
    result = parser.parse(file_path)
    if return_json:
        return json.dumps(result.pages, indent=2)
    return result.text


def parse_folder(
    input_folder: str, output_folder: str, extension_filter: str | None = None
) -> str:
    parser = get_liteparse()
    result = parser.batch_parse(
        input_folder, output_folder, extension_filter=extension_filter
    )
    files = [os.path.join(result.output_dir, f) for f in os.listdir(result.output_dir)]
    return f"These are the parsed text files:\n-{'\n-'.join(files)}\n. Use the 'read_file' tool to read one or more of them."


def read_file(file_path: str) -> str:
    with open(file_path, "r") as f:
        content = f.read()
    return content


def list_current_folder_content() -> str:
    fls = []
    for root, dirs, files in os.walk(Path.cwd()):
        relative = os.path.relpath(root, Path.cwd())
        depth = 0 if relative == "." else len(relative.split(os.sep))
        if depth >= 10:
            dirs.clear()
            continue
        dirs[:] = [d for d in dirs if d not in DIRS_TO_AVOID]
        for f in files:
            fls.append(os.path.join(root, f))
    return "\n- " + "\n- ".join(fls)
