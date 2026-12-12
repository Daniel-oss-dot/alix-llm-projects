"""Official MCP SDK server; no third-party FastMCP implementation or import side effects."""

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError as exc:
    if exc.name != "mcp.server.fastmcp":
        raise
    # The installed SDK v2 renamed its official FastMCP class to MCPServer.
    from mcp.server.mcpserver import MCPServer as FastMCP

from .registry import ToolExecutor


def create_tutor_mcp_server(tool_executor: ToolExecutor) -> FastMCP:
    server = FastMCP("Alix Speaking Tutor")

    # Leave semantic validation to the executor so validation failures have the
    # same result envelope as local/Function Calling calls. MCP still publishes
    # typed parameter shapes and checks the outer invocation structure.
    @server.tool()
    def search_speaking_topics(
        topic_keyword: str, cefr_level: str = "B1", category: str = "any", top_k: int = 3
    ) -> dict[str, Any]:
        """Search CEFR-filtered speaking exam topics or scenario dialogues."""
        return tool_executor.execute(
            "search_speaking_topics",
            {
                "topic_keyword": topic_keyword,
                "cefr_level": cefr_level,
                "category": category,
                "top_k": top_k,
            },
        ).model_dump(mode="json")

    @server.tool()
    def polish_spoken_expression(
        learner_sentence: str, target_cefr: str = "B2", register_style: str = "ielts_speaking"
    ) -> dict[str, Any]:
        """Polish spoken English with validated input and resilient local diagnosis."""
        return tool_executor.execute(
            "polish_spoken_expression",
            {
                "learner_sentence": learner_sentence,
                "target_cefr": target_cefr,
                "register_style": register_style,
            },
        ).model_dump(mode="json")

    @server.tool()
    def generate_weakness_drills(
        grammar_tag: str, cefr_level: str = "B1", count: int = 3
    ) -> dict[str, Any]:
        """Generate targeted grammar practice and verified reference patterns."""
        return tool_executor.execute(
            "generate_weakness_drills",
            {
                "grammar_tag": grammar_tag,
                "cefr_level": cefr_level,
                "count": count,
            },
        ).model_dump(mode="json")

    return server
