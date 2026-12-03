
from pydantic import BaseModel, Field
from typing import TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder






from langchain_openai import ChatOpenAI
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XDMIIYI.S2Rb.MEUCIALHez7sCCQICJiD5-yZnvpoIdNtxmvz0A_KLnCUFLhgAiEAzo39JchcEfUkU-urs_wT6P9O8i8C9ryWuAn0kb0NYWo",
    base_url="https://ws-swys8txpak7q705z.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)

# 子图1
class SubState1(TypedDict):
    foo: list

def node1_1(state: SubState1) -> SubState1:
    return {"foo": [state["foo"][-1] + 1]}

sub_graph1 = StateGraph(SubState1)
sub_graph1.add_node("node1", node1_1)

sub_graph1.add_edge(START, "node1")
sub_graph1.add_edge("node1", END)

sub_graph1= sub_graph1.compile()


# 子图2
class SubState2(TypedDict):
    foo: list
    
def node2_1(state: SubState2) -> SubState2:
    return {"foo": [state["foo"][-1] + 2]}

def node2_2(state: SubState2) -> SubState2:
    return {"foo": [state["foo"][-1] + 3]}

sub_graph2 = StateGraph(SubState2)

sub_graph2.add_node("node1", node2_1)
sub_graph2.add_node("node2", node2_2)
sub_graph2.add_edge(START, "node1")
sub_graph2.add_edge("node1", "node2")
sub_graph2.add_edge("node2", END)

sub_graph2= sub_graph2.compile()


#主图
class State(TypedDict):
    foo: Annotated[list[int],add]
    messages: Annotated[list[AnyMessage], add_messages]
    route:str

prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个路由器，请根据用户的输入判断应该走哪个分支。
     如果是奇数,直接输出 "sub1" 。如果是偶数,直接输出 "sub2" 。'''),
    MessagesPlaceholder(variable_name="messages"),  #input 放入 messages
])


chain = prompt | model
def node(state:State)->State:
    user_text = state["messages"][-1].content if state.get("messages") else ""
    res = chain.invoke({"messages": [HumanMessage(content=user_text)]})
    
    return {"route":res.content.strip()}
    
    
# def decission(state:State)->str:
#     if state["foo"][-1] %2 == 1:
#         return "sub1"
#     elif state["foo"][-1] %2 == 0:
#         return "sub2"
def decission(state: State) -> str:
    return state["route"]


main_graph = StateGraph(State)
main_graph.add_node("sub_route", node)
main_graph.add_node("sub1", sub_graph1)
main_graph.add_node("sub2", sub_graph2)

main_graph.add_edge(START,"sub_route")
main_graph.add_conditional_edges("sub_route",decission,["sub1","sub2"])
main_graph.add_edge("sub1",END)
main_graph.add_edge("sub2",END)

main_graph = main_graph.compile()


# user_input = input("请输入一个整数：")
# try:
#     num = int(user_input)
# except ValueError:
#     print("输入无效，请输入整数")
#     raise

# res = main_graph.invoke({"foo": [num], "messages": []})
# print(res)
def main():
    user_input = input("请输入一个整数：")
    try:
        num = int(user_input)
    except ValueError:
        print("输入无效，请输入整数")
        return

    res = main_graph.invoke({
        "foo": [num],
        "messages": [HumanMessage(content=str(num))],
    })
    print(res)


if __name__ == "__main__":
    # main()
    main_graph.get_graph().draw_mermaid_png(output_file_path="./graph.png")   