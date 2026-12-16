from mcp.server.mcpserver import MCPServer
from mineru.parser import MinerUApiParser


mcp_server = MCPServer(name="mineru_service")

_parser = MinerUApiParser(
    api_url="http://127.0.0.1:8001",
    tier="basic",
    include_images=True,
)


@mcp_server.tool()
async def parse_document(file_source: str,) -> str:
    """将文档（本地路径或 URL）转换为 Markdown 格式。

    Args:
        file_source: 文档的本地绝对路径或可访问的 URL。
        language: 文档语言，默认中文 "ch"，可选 "en" 等。
        enable_ocr: 是否启用 OCR 处理扫描件，默认关闭。
    """
    try:
        # result = _parser.parse(file_source)
        result = await _parser.parse_async(
                file_source,
                page_range="1-20",
                status_callback=lambda status: print(f"status: {status}"),
                cancel_on_cancel=True,
            )

        return result.markdown()
    except Exception as exc:
        return f"解析失败: {exc}"

if __name__ == "__main__":
    mcp_server.run(transport="sse", host="0.0.0.0", port=8000, )
    #mineru-api --host 0.0.0.0 --port 8001