"""Chatter agent module.

This module provides the unified Aria agent — a single conversational agent
that handles all tasks using core + file tools + the ``ax`` dispatcher for
domain-specific capabilities (web search, documents, research, and more).
"""

from llama_index.core.agent import FunctionAgent
from llama_index.core.agent.workflow import AgentOutput
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.memory import BaseMemory
from llama_index.core.workflow import Context
from loguru import logger

from aria.agents.instructions import load_agent_instructions
from aria.tools.registry import AX, CORE_LITE, FILES_LITE, get_tools


class ChatterAgent(FunctionAgent):
    """
    The unified Aria agent.

    Handles natural dialogue, general knowledge, and file operations
    directly. Domain-specific tasks (web search, documents, research,
    memory, and more) are delegated to the ``ax`` dispatcher.
    """

    async def finalize(
        self, ctx: Context, output: AgentOutput, memory: BaseMemory
    ) -> AgentOutput:
        """Save only durable turns to memory — not the turn's tool traffic.

        LlamaIndex's default ``FunctionAgent.finalize`` writes the whole
        scratchpad (assistant tool-call blocks plus tool-role JSON results)
        into memory. Those messages then ride along in every later turn
        until the history budget flushes them, wasting thousands of tokens.
        Keep only steered user messages (which are durable turns) and the
        final assistant response; tool outputs remain in ``tool_runs``.

        Args:
            ctx: Workflow context holding the agent scratchpad.
            output: Agent output whose response is the final assistant turn.
            memory: Conversation memory to persist durable turns into.

        Returns:
            The unchanged *output*.
        """
        scratchpad: list[ChatMessage] = await ctx.store.get(
            self.scratchpad_key, default=[]
        )
        steered = [m for m in scratchpad if m.role == MessageRole.USER]
        if steered:
            await memory.aput_messages(steered)
        await memory.aput(output.response)
        await ctx.store.set(self.scratchpad_key, [])
        return output

    @staticmethod
    def get_system_prompt(extras: str | None = None) -> str:
        """
        Constructs the system prompt for the agent from the consolidated
        instruction file plus optional extra context.

        Args:
            extras: Additional context or instructions to append to the base
                instructions. Defaults to None (no extra context).

        Returns:
            The combined system prompt as a string.
        """
        return load_agent_instructions(
            agent_name="aria", extras=extras, base_sections=[]
        )

    @classmethod
    def get_instructions(cls) -> str:
        """Return the full system prompt as the agent would see it at runtime.

        Loads the consolidated ``aria.md`` instructions with the runtime
        extras (date, OS, workspace, agent ID) that ``get_agent_workflow``
        generates via ``get_instructions_extras``.

        Returns:
            The complete system prompt string.
        """
        from aria.llm import get_instructions_extras

        extras = get_instructions_extras(agent_name="aria")
        return cls.get_system_prompt(extras=extras)


def get_agent(
    llm: LLM,
    extras: str | None = None,
) -> ChatterAgent:
    """Factory function to create and return a ChatterAgent instance.

    Loads core + file tools + the unified ``ax`` dispatcher from the
    registry. Domain tools (web, browser, documents, research, memory,
    processes, http, python, mcp) are accessed through the ``ax`` tool directly.

    Args:
        llm: The language model to use for generating responses.
        extras: Optional additional context or instructions to customize the
            agent's behavior.

    Returns:
        A configured ChatterAgent instance ready for conversation.
    """

    tools = get_tools([CORE_LITE, FILES_LITE, AX])

    logger.debug(f"Creating ChatterAgent with {len(tools)} tools")

    agent = ChatterAgent(
        name="Aria",
        description=(
            "A local research and engineering tool for verified answers, "
            "file work, shell execution, and web research"
        ),
        tools=tools,
        llm=llm,
        system_prompt=ChatterAgent.get_system_prompt(extras=extras),
        streaming=True,
        verbose=False,
    )

    return agent
