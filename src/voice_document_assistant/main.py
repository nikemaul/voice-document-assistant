import asyncio

from .agent import VoiceDocumentAssistant


def main() -> None:
    assistant = VoiceDocumentAssistant()
    asyncio.run(assistant.start())
