"""Conversational agent layers for ThyRGAgent."""

__all__ = ["ThyRGConversationalAgent", "OuterAgentRuntime"]


def __getattr__(name):
    if name == "ThyRGConversationalAgent":
        from .agent import ThyRGConversationalAgent

        return ThyRGConversationalAgent
    if name == "OuterAgentRuntime":
        from .graph import OuterAgentRuntime

        return OuterAgentRuntime
    raise AttributeError(name)
