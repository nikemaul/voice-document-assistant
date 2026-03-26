from google.genai.types import FunctionDeclaration, Schema, Type

parse_file_function = FunctionDeclaration(
    description="Parse an unstructured file (PDF, Office documents, image) into text (or a structured JSON representation).",
    name="parse_file",
    parameters=Schema(
        properties={
            "file_path": Schema(
                type=Type.STRING, description="Path of the unstructured file to parse"
            ),
            "return_json": Schema(
                type=Type.BOOLEAN,
                description="Output the result as a JSON array of pages with bounding boxes. Defaults to False.",
            ),
        },
        type=Type.OBJECT,
        required=["file_path"],
    ),
    response=Schema(
        properties={
            "result": Schema(
                description="Either the parsed text of the file (if return_json = False) or the serialized JSON array of pages with bounding boxes (if return_json = True)",
                type=Type.STRING,
            )
        },
        required=["result"],
        type=Type.OBJECT,
    ),
)

parse_folder_function = FunctionDeclaration(
    name="parse_folder",
    description="Parse all the unstructured files (PDF, Office documents, image - optionally filtering them by extension) contained within an input folder, and save them as text files to an output folder.",
    parameters=Schema(
        properties={
            "input_folder": Schema(
                type=Type.STRING,
                description="Path to the folder containing the files to be parsed.",
            ),
            "output_folder": Schema(
                type=Type.STRING,
                description="Path to the folder where the parsed text files should be saved.",
            ),
            "extension_filter": Schema(
                type=Type.STRING,
                description="Filter to parse only a specific file extension (e.g. '.pdf' or '.docx'). Optional (all supported files will be parsed).",
            ),
        },
        required=["input_folder", "output_folder"],
        type=Type.OBJECT,
    ),
    response=Schema(
        properties={
            "result": Schema(
                description="The list of parsed text files.",
                type=Type.STRING,
            )
        },
        required=["result"],
        type=Type.OBJECT,
    ),
)

read_file_function = FunctionDeclaration(
    name="read_file",
    description="Read a text-based file. Especially useful to read files that were output by the `parse_folder` tool.",
    parameters=Schema(
        properties={
            "file_path": Schema(
                type=Type.STRING, description="Path of the text-based file to read."
            )
        },
        required=["file_path"],
        type=Type.OBJECT,
    ),
    response=Schema(
        properties={
            "result": Schema(
                description="The content of the file.",
                type=Type.STRING,
            )
        },
        required=["result"],
        type=Type.OBJECT,
    ),
)

list_current_folder_content_function = FunctionDeclaration(
    name="list_current_folder_content",
    description="List the content of the current folder (recursively).",
    parameters=Schema(
        properties={},
        required=[],
        type=Type.OBJECT,
    ),
    response=Schema(
        properties={
            "result": Schema(
                description="A list of files contained in the current folder and in its subfolders.",
                type=Type.STRING,
            )
        },
        required=["result"],
        type=Type.OBJECT,
    ),
)
