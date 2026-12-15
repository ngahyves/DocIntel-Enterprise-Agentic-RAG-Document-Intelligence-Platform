"""Test the MCP server without Node.js. Spawns the server via stdio and calls each tool."""

import asyncio
import sys
import traceback
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def call_tool(session: ClientSession, name: str, args: dict) -> None:
    print(f"\n{name}:")
    try:
        result = await session.call_tool(name, args)
        if result.is_error:
            print(f" TOOL ERROR: {result.content[0].text[:600]}")
        else:
            print(f"{result.content[0].text[:600]}")
    except Exception as e:
        print(f"CLIENT ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()


async def main() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print(f"\nTools available ({len(tools.tools)}):")
            for t in tools.tools:
                print(f"   - {t.name}")

            await call_tool(
                session,
                "classify_document",
                {"text": "Invoice INV-001, total 500 EUR, vendor Acme Corp"},
            )
            await call_tool(
                session,
                "search_documents",
                {"query": "revenue 2023", "corpus": "reference", "top_k": 2},
            )
            await call_tool(
                session,
                "answer_question",
                {"query": "What was the value recorded on 1983-10-31?", "corpus": "reference"},
            )

            # Optional: test ingest_document if a sample file exists in data/uploads/
            uploads_dir = Path("data/uploads")
            sample_files = [f for f in uploads_dir.glob("*") if f.is_file()] if uploads_dir.exists() else []
            if sample_files:
                await call_tool(
                    session,
                    "ingest_document",
                    {"file_path": str(sample_files[0])},
                )


if __name__ == "__main__":
    asyncio.run(main())
