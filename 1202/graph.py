from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated # 定义state的数据结构
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field  # 定义结构化输出
from langchain.tools import tool
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage,SystemMessage
import operator



from langchain_openai import ChatOpenAI
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XDMIIYI.S2Rb.MEUCIALHez7sCCQICJiD5-yZnvpoIdNtxmvz0A_KLnCUFLhgAiEAzo39JchcEfUkU-urs_wT6P9O8i8C9ryWuAn0kb0NYWo",
    base_url="https://ws-swys8txpak7q705z.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)


class S(TypedDict):  # State:TypedDict定义state的数据类型  本质是一个类型字典
    history: Annotated[list, operator.add]  #拼接历史消息，不再覆盖


def get_weather(city:str) -> str:  #(city:str)输入必须是字符串，-> str输出必须是字符串
    """获取城市天气"""  #描述工具作用
    return f"The weather in {city} is sunny."
def add(a:int, b:int) -> int:
    """相加"""
    c = a + b
    return c

def run_tool(tool_name:str,parameters:dict) ->str:
    if tool_name == "get_weather":
        result = get_weather(**parameters)
        return result
    elif tool_name == "add":
        result = add(**parameters) 
        return result
    else:
        print("工具不存在")
    
    
tools = """
get_weather(city: str) -> str: #  city: 城市名称 工具函数 返回天气信息
add(a: int, b: int) -> int: #  a: 第一个数  b: 第二个数   工具函数 返回两个数的和

例子:{'tool_name': 'get_weather', 'parameters': {'city': '北京'}}
"""


prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个ai助手,你有以下工具可以使用：{tool}，请根据用户的问题选择合适的工具。
你必须只输出一个 JSON 对象。
需要调用工具时：
{{"tool_name": "get_weather", "parameters": {{"city": "北京"}}}}
不需要工具时：
{{"content_message": "回复用户的内容"}}'''),
    MessagesPlaceholder(variable_name="history"),  #input 放入 history
])


chain = prompt | model | JsonOutputParser()
def node1(state:S)->str:  # 第一个节点，调模型
    response = chain.invoke({"tool": tools, "history": state["history"]})
    
    if not isinstance(response, dict):         
        return {"history": [AIMessage(content=str(response))]}
    
    if "tool_name" in response:
        # 用 AIMessage 承载“要调用工具”的意图
        ai_msg = AIMessage(
            content="",
            additional_kwargs={"tool_name": response["tool_name"],
                            "parameters": response["parameters"]},
        )
        return {"history": [ai_msg]}
    else:
        return {"history": [AIMessage(content=response["content_message"])]}
        
def node2(state:S)->str:
    message = state["history"][-1]
    tool_name = message.additional_kwargs["tool_name"]
    parameters = message.additional_kwargs["parameters"]
    result = run_tool(tool_name, parameters)
    print(result)
    return {"history":[HumanMessage(content=f"工具的执行结果：{result}")]}


def should_continue(state:S)->str:
    message = state["history"][-1]
    if isinstance(message, AIMessage) and message.additional_kwargs.get("tool_name"):
        return "node2"
    return END
    


graph = StateGraph(S)
graph.add_node("node1", node1)
graph.add_edge(START, "node1")

graph.add_node("tool", node2)
graph.add_conditional_edges("node1",should_continue,["tool",END])
graph.add_edge("tool", "node1")

checkpoint = InMemorySaver()
compiled_graph = graph.compile(checkpointer=checkpoint)


def main():
    config = {"configurable": {"thread_id": "demo-1"}}
    while True:
        user_input = input("请输入问题：")
        for event in compiled_graph.stream(
            {"history": [HumanMessage(content=user_input)]},
            config=config,
        ):
            # 打印每个节点产生的最终 AI 回复
            for node_name, node_state in event.items():
                if node_name == "node1":
                    message = node_state["history"][-1]
                    if message.content:
                        print(message.content)



if __name__ == "__main__":
    main()
    # compiled_graph.get_graph().draw_mermaid_png(output_file_path="./graph.png")   





















