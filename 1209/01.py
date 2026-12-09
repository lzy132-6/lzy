
from typing import Callable
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain.agents.middleware import (
                                         wrap_model_call,
                                         ModelRequest,
                                         ModelResponse,
                                         wrap_tool_call,
                                         SummarizationMiddleware,
                                         dynamic_prompt,
)
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_core.tools import tool
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
import json
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

model = ChatOpenAI(
    model="qwen4-max",
    api_key=cfg["api_key"],
    base_url=cfg["base_url"],
    extra_body={"enable_thinking": False}
)


# 子图1 -----------------------------------
@tool
def get_weather(city:str)->str:
    "获取指定城市的天气"
    data = {
        "北京":"sunny",
        "天津":"windy",
        "上海":"rainy",
        "成都":"foggy"
    }
    return data.get(city,"暂无数据")


sub_agent1 = create_agent(
    model = model,
    tools = [get_weather],
    system_prompt="你是一个天气助手，请根据用户查询的城市获取其相关的天气信息",
)

@tool
def ask_weather(question:str)->str:
    "向天气助手提问，获取城市的天气信息"
    result = sub_agent1.invoke({"messages":[{ "role":"user" , "content":question }]})
    return result["messages"][-1].content

# 子图2 -----------------------------------

@dynamic_prompt
def new_prompt(request: ModelRequest) -> str:
    # print(request)
    return "你是一个老师，请根据用户的问题给出答案"
    


sub_agent2 = create_agent(
    model = model,
    system_prompt = "你是一个聊天助手，请根据用户的问题提供回答", 
    middleware = [new_prompt]
)

@tool
def talk(question:str)->str:
    "向聊天助手提问，获取回答"
    result = sub_agent2.invoke({"messages":[{ "role":"user" , "content":question }]})
    return result["messages"][-1].content


# 中间件  -----------------------------------

@wrap_model_call
def retry_model(request: ModelRequest,handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    last_error = None
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            last_error = e
    raise last_error


BLOCKED_TOOLS = {"user1":{"delete_file", "ask_weather"}}  # 禁止调用的工具:


@wrap_tool_call
def retry_tool(request: ToolCallRequest,handler: Callable[[ToolCallRequest], ToolMessage]) -> ToolMessage:

    context = request.runtime.context
    user_id = context.user_id
    if user_id in BLOCKED_TOOLS and request.tool_call["name"] in BLOCKED_TOOLS[user_id]:
        return ToolMessage(content="工具被禁止调用",tool_call_id=request.tool_call["id"])

    error_count = 0
    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                return ToolMessage(content=str(e),tool_call_id=request.tool_call["id"])

summarization_middleware = SummarizationMiddleware(model=model,trigger=("messages", 10),keep=("messages", 4))  #超过10条，压缩到4条


# 主图  -----------------------------------

@dataclass
class MyContext:
    user_id: str

memory = InMemorySaver()

main_agent = create_agent(
    model = model,
    tools = [ask_weather,talk],
    system_prompt = "你是一个路由器，请根据用户输入的问题判断应该调用什么工具。",
    middleware =  [retry_model,retry_tool,summarization_middleware],
    context_schema=MyContext,   # 声明上下文结构
    checkpointer=memory,
)


def main():
    config = {"configurable": {"thread_id": "session_1"}}
    while True:
        user_input = input("请输入问题：")
        res = main_agent.invoke(
            {"messages":[{ "role":"user" , "content":user_input }]},
            context={"user_id": "user1"},
            config=config,
            )
        
        print(res)
        print("-----------------------")
        print(res["messages"][-1].content)


if __name__ == "__main__":
    main()
    # main_agent.get_graph().draw_mermaid_png(output_file_path="./graph.png")   
