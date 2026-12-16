import asyncio
import json
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

model = ChatOpenAI(
    model="qwen4-max",
    api_key=cfg["llm"]["api_key"],
    base_url=cfg["llm"]["base_url"],
    extra_body={"enable_thinking": False}
)

async def main():
    # 连接到你的 MinerU MCP 服务（SSE 端点）
    async with MCPAdapter("http://127.0.0.1:8000/sse") as adapter:
        tools = await adapter.list_tools()
        
        agent = create_agent(
            model=model,
            tools=tools,  # 把 MCP 工具传进去
            system_prompt="你是一个智能文档解析助手，请根据用户提供的文件/文件路径，解析文档,回答问题。"
        )
        
        result = await agent.ainvoke({
            "messages": [{"role": "user", "content": "帮我解析 D:\\model\\RAG.pdf"}]
        })
        print(result)

if __name__ == "__main__":
    asyncio.run(main())