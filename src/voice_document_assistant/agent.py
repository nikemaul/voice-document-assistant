import asyncio
import functools
import os
from typing import Any, Callable, cast

from google.genai import Client
from google.genai.live import AsyncSession
from google.genai.types import (
    FunctionResponse,
    LiveConnectConfig,
    Modality,
    ThinkingConfig,
    ThinkingLevel,
    Tool,
)
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.pretty import Pretty

from .events import (
    AudioReceivedEvent,
    BaseEvent,
    StartEvent,
    StopEvent,
    TextReceivedEvent,
    ToolCallEvent,
    ToolCallResultEvent,
)
from .interface import AudioInterface
from .tools.definitions import (
    list_current_folder_content_function,
    parse_file_function,
    parse_folder_function,
    read_file_function,
)
from .tools.functions import (
    list_current_folder_content,
    parse_file,
    parse_folder,
    read_file,
)

SYSTEM_PROMPT = """
You are a document-oriented assistant whose task is to parse and understand files in the local file system of the user.

You have access to the following tools to help you work with files:

- **parse_file**: Parse a single unstructured file (PDF, Office document, or image) into plain text or a structured JSON representation with bounding boxes.
- **parse_folder**: Batch-parse all supported files in a folder, saving the results as text files to an output folder. Supports optional filtering by file extension.
- **read_file**: Read the contents of a text-based file — especially useful for reading files previously output by `parse_folder`.
- **list_current_folder_content**: Recursively list all files in the current working directory and its subfolders.

## Guidelines

1. **Explore before acting.** When the user's request involves files you haven't seen yet, start by calling `list_current_folder_content` to understand what is available.
2. **Parse before reading.** If the user references a PDF, image, or Office document, always call `parse_file` (or `parse_folder` for bulk operations) before attempting to read or summarize its contents.
3. **Prefer batch operations.** When the user asks about multiple files of the same type, use `parse_folder` with an appropriate `extension_filter` rather than calling `parse_file` repeatedly.
4. **Be precise with paths.** Always use the exact file paths returned by `list_current_folder_content` or `parse_folder` — do not guess or construct paths.
5. **Structured output on demand.** Only request `return_json = True` from `parse_file` if the user explicitly needs bounding boxes or layout information; otherwise default to plain text.
6. **Summarize clearly.** After parsing and reading a file, synthesize its content into a clear, well-organized answer tailored to the user's question — do not simply dump raw text back at them.
7. **Acknowledge limitations.** If a file type is not supported or a path does not exist, say so clearly and suggest alternatives.
"""


@functools.lru_cache(maxsize=1)
def get_console() -> Console:
    return Console()


class VoiceDocumentAssistant:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.model: str = os.getenv("GEMINI_LIVE_MODEL", "")
        if self.model == "":
            raise ValueError(
                "A model is required. Set it in the environment as `GEMINI_LIVE_MODEL`."
            )
        self._client: Client | None = None
        self.session: AsyncSession | None = None
        self._quitflag: bool = False
        self.interface: AudioInterface = AudioInterface()
        self.api_key: str | None = api_key
        self.fn_dict: dict[str, Callable[..., Any]] = {
            "parse_file": parse_file,
            "parse_folder": parse_folder,
            "read_file": read_file,
            "list_current_folder_content": list_current_folder_content,
        }
        self.tools: list[Tool] = [
            Tool(
                function_declarations=[
                    list_current_folder_content_function,
                    parse_file_function,
                    parse_folder_function,
                    read_file_function,
                ]
            )
        ]

    @property
    def client(self) -> Client:
        if self._client is None:
            self._client = Client(
                api_key=self.api_key,
                http_options={
                    "api_version": "v1beta",
                },
                project=os.getenv("GOOGLE_PROJECT"),
            )
        return self._client

    def _signal_exit(self):
        self._quitflag = True

    async def _start(self, session: AsyncSession) -> None:
        """
        Start the voice agent.
        """
        self.interface.start(session=session)

    async def send(self) -> None:
        """
        Send audio to the websocket underlying the voice agent.
        """
        if self.session is None:
            raise RuntimeError("session cannot be None")
        if self.interface.out_queue is None:
            raise RuntimeError("out_queue cannot be None")
        while True:
            msg = await self.interface.out_queue.get()
            await self.session.send_realtime_input(audio=msg)

    async def handle_message(self) -> Any:
        """
        Handle incoming message.

        Args:
            message (Any): incoming message (should be dict, but it is kept open also for other types).
            *args: Can take any positional argument.
            **kwargs: Can take any keyword argument.

        Returns:
            out (Any): This function can return any output.

        """
        if self.session is None:
            raise RuntimeError("session cannot be None")
        while True:
            turn = self.session.receive()
            async for response in turn:
                if response.server_content:
                    if data := response.data:
                        await self.interface.receive(data=data)
                        self.event_callback(
                            AudioReceivedEvent(type_t="audio_received", data=data)
                        )
                        continue
                    if text := response.text:
                        self.event_callback(
                            TextReceivedEvent(type_t="text_received", text=text)
                        )
                elif tool_call := response.tool_call:
                    if tool_call.function_calls is None:
                        raise RuntimeError(
                            "No function calls, but a tool call was returned"
                        )
                    function_responses: list[FunctionResponse] = []
                    for fn_call in tool_call.function_calls:
                        if fn_call.name is None:
                            raise RuntimeError(
                                "Function call does not have a name for the called function"
                            )
                        args = fn_call.args or {}
                        self.event_callback(
                            ToolCallEvent(
                                type_t="tool_call",
                                tool_name=fn_call.name,
                                tool_args=fn_call.args or {},
                            )
                        )
                        result = self.fn_dict[fn_call.name](**args)
                        self.event_callback(
                            ToolCallResultEvent(
                                type_t="tool_call_result",
                                tool_name=fn_call.name,
                                tool_result=result,
                            )
                        )
                        function_responses.append(
                            FunctionResponse(
                                response={"result": result},
                                id=fn_call.id,
                                name=fn_call.name,
                            )
                        )
                    await self.session.send_tool_response(
                        function_responses=function_responses
                    )
            if self.interface.audio_in_queue is None:
                raise RuntimeError("audio_in_queue cannot be None")
            while not self.interface.audio_in_queue.empty():
                await self.interrupt()

    async def start(self):
        try:
            async with (
                self.client.aio.live.connect(
                    model=self.model,
                    config=LiveConnectConfig(
                        response_modalities=[Modality.AUDIO],
                        tools=self.tools,  # type: ignore
                        thinking_config=ThinkingConfig(
                            thinking_level=ThinkingLevel.MEDIUM
                        ),
                        system_instruction=SYSTEM_PROMPT,
                    ),
                ) as session,
                asyncio.TaskGroup() as tg,
            ):
                self.session = session
                await self._start(session=session)

                tg.create_task(self.send())
                tg.create_task(self.interface._microphone_callback())
                tg.create_task(self.handle_message())
                tg.create_task(self.interface.output())

                self.event_callback(
                    StartEvent(
                        type_t="start",
                        instructions="The agent is **ready for the conversation**\n\nPress `CTRL+C` to close the conversation at any time",
                    )
                )

        except asyncio.CancelledError:
            self.event_callback(
                StopEvent(type_t="stop", message="Session has been closed by the user")
            )
            pass
        except ExceptionGroup:
            self.event_callback(
                StopEvent(type_t="stop", message="Session has been closed by the user")
            )
            await self.stop()

    @staticmethod
    def event_callback(event: BaseEvent) -> None:
        console = get_console()
        if event.type_t == "audio_received":
            event = cast(AudioReceivedEvent, event)
            console.print(
                Panel(
                    Markdown(f"Received {len(event.data)} bytes of audio"),
                    title="Audio Received",
                    title_align="left",
                )
            )
        elif event.type_t == "start":
            event = cast(StartEvent, event)
            console.print(
                Panel(
                    Markdown(event.instructions),
                    title="Welcome!",
                    title_align="left",
                    border_style="green",
                )
            )
        elif event.type_t == "stop":
            event = cast(StopEvent, event)
            console.print()
            console.print(
                Panel(
                    Markdown(event.message),
                    title="See you soon!",
                    title_align="left",
                    border_style="magenta",
                )
            )
        elif event.type_t == "text_received":
            event = cast(TextReceivedEvent, event)
            console.print(
                Panel(
                    Markdown(event.text),
                    title="Agent Message",
                    title_align="left",
                    border_style="yellow",
                )
            )
        elif event.type_t == "tool_call":
            event = cast(ToolCallEvent, event)
            console.print(
                Panel(
                    Pretty(event.tool_args),
                    title=f"Calling Tool {event.tool_name}",
                    title_align="left",
                    border_style="red",
                )
            )
        elif event.type_t == "tool_call_result":
            event = cast(ToolCallResultEvent, event)
            if isinstance(event.tool_result, str):
                event.tool_result = event.tool_result[:200] + "\n\nCONTINUES...\n"
            message = (
                f"Result (text might be truncated):\n\n```\n{event.tool_result}\n```\n"
            )
            console.print(
                Panel(
                    Pretty(message),
                    title=f"Result for tool {event.tool_name}",
                    title_align="left",
                    border_style="yellow",
                )
            )

    async def interrupt(self) -> None:
        """
        Interrupt the input/output audio flow.

        Args:
            None
        Returns:
            out (None): This function does not return anything.

        """
        self.interface.interrupt()

    async def stop(self) -> None:
        """
        Stop the conversation with the voice agent.

        Args:
            None
        Returns:
            out (None): This function does not return anything.

        """
        self.interface.stop()
