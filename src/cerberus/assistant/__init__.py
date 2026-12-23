"""Ask Cerberus: a read-only assistant over the engine's own data.

Layers, in the order a question passes through them (docs/ASSISTANT.md has the full account):
permissions -> input guardrail -> cache -> router -> model with read-only tools and doc retrieval
-> output guardrail -> trace. With no API key the same tools and retrieval answer deterministically.
"""

from cerberus.assistant.agent import Answer, Assistant

__all__ = ["Answer", "Assistant"]
