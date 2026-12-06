
from pydantic import BaseModel, Field
from typing import TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from pydantic import BaseModel, Field
from typing import Literal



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

# 子图1 ---------------------------------------------------
class SubState1(TypedDict):
    foo: list
    source: str
    reason: str 

sub1_prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个数学计算助手，请根据用户的输入进行回复。'''),
     MessagesPlaceholder(variable_name="messages"),
])

sub1_chain = sub1_prompt | model
def node1_1(state: SubState1) -> SubState1:
    user_text = state["foo"][0] if len(state["foo"]) > 1 else state["foo"][-1]
    feedback = state.get("reason", "")
    if feedback:
        content = f"用户问题：{user_text}\n\n上次回答被要求修改，理由：{feedback}\n请重新回答。"
    else:
        content = user_text
    res = sub1_chain.invoke({"messages": [HumanMessage(content=content)]})
    return {"foo": [res.content], "source": "sub1"}

sub_graph1 = StateGraph(SubState1)
sub_graph1.add_node("node1", node1_1)

sub_graph1.add_edge(START, "node1")
sub_graph1.add_edge("node1", END)

sub_graph1= sub_graph1.compile()


# 子图2 ---------------------------------------------------
class SubState2(TypedDict):
    foo: list 
    source: str
    reason: str 

sub2_prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个私人助手，请根据用户的输入进行回复。'''),
    MessagesPlaceholder(variable_name="messages"),
])

sub2_chain = sub2_prompt | model
def node2_1(state: SubState2) -> SubState2:
    user_text = state["foo"][0] if len(state["foo"]) > 1 else state["foo"][-1]
    feedback = state.get("reason", "")
    if feedback:
        content = f"用户问题：{user_text}\n\n上次回答被要求修改，理由：{feedback}\n请重新回答。"
    else:
        content = user_text
    res = sub2_chain.invoke({"messages": [HumanMessage(content=content)]})
    return {"foo": [res.content], "source": "sub2"}


sub_graph2 = StateGraph(SubState2)

sub_graph2.add_node("node1", node2_1)
sub_graph2.add_edge(START, "node1")
sub_graph2.add_edge("node1", END)

sub_graph2= sub_graph2.compile()

 
# 审查节点 ---------------------------------------------------
class RState(TypedDict):
    foo: list

class ReviewResult(BaseModel):
    res: Literal["pass", "revise"] = Field(
        description="审查结论：pass 表示通过，revise 表示需要修改"
    )
    reason: str = Field(
        default="",
        description="如果 res 是 revise，给出具体的修改理由；如果 res 是 pass，留空即可"
    )

review_model = model.with_structured_output(ReviewResult)


review_prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个审查助手，请根据问题和回答判断：
     回答是否直接回应了问题的核心？是否包含明显的事实错误或答非所问？
     如果合格返回 pass,否则返回 revise 并给出修改理由。
     '''),
    MessagesPlaceholder(variable_name="messages"),
])

review_chain = review_prompt | review_model
def review_node(state:RState):
    answer = state["foo"][-1]
    question = state["foo"][0] if len(state["foo"]) > 1 else "（未知问题）"

    content = f"用户问题：{question}。子 Agent 的回答：{answer}"
    result = review_chain.invoke({"messages": [HumanMessage(content=content)]})
    return {
        "res": result.res,
        "reason": result.reason,
        "retry_count": state.get("retry_count", 0) + (1 if result.res == "revise" else 0),
    }


#主图 ---------------------------------------------------
class State(TypedDict):
    foo: Annotated[list,add]
    messages_main: Annotated[list[AnyMessage], add_messages]
    route:str
    res: str          # review 结论
    reason: str       # 修改理由
    source: str       # 记录来自哪个子图，驳回时回哪
    retry_count: int  # 重试次数

main_prompt = ChatPromptTemplate.from_messages([  # PromptTemplate 提示词模板
    ("system", '''你是一个路由器，请根据用户输入的问题判断应该走哪个分支。
     如果是与数学计算相关的问题,直接输出 "sub1" 。如果不是与数学计算相关的问题,直接输出 "sub2" 。'''),
    MessagesPlaceholder(variable_name="messages_main"),  #input 放入 messages
])


main_chain = main_prompt | model
def node(state:State)->State:
    user_text = state["messages_main"][-1].content if state.get("messages_main") else ""
    res = main_chain.invoke({"messages_main": [HumanMessage(content=user_text)]})
    
    return {"route":res.content.strip()}
    
    
def decission(state: State) -> str:
    return state["route"]

def route_after_review(state: State) -> str:
    if state.get("res") == "pass":
        return END
    if state.get("retry_count", 0) >= 2:   # 最多重试 2 次
        return END
    return state.get("source")     # 回到来源子图重做


main_graph = StateGraph(State)
main_graph.add_node("sub_route", node)
main_graph.add_node("sub1", sub_graph1)
main_graph.add_node("sub2", sub_graph2)
main_graph.add_node("review", review_node)

main_graph.add_edge(START,"sub_route")
main_graph.add_conditional_edges("sub_route",decission,["sub1","sub2"])
main_graph.add_edge("sub1", "review")
main_graph.add_edge("sub2", "review")
main_graph.add_conditional_edges("review",route_after_review,["sub1","sub2",END])

main_graph = main_graph.compile()



def main():
    user_input = input("请输入你的问题：")

    res = main_graph.invoke({
        "foo": [user_input],
        "messages_main": [HumanMessage(content=str(user_input))],
    })
    print(res)
    print("-------------------")
    print(res["foo"][-1])

if __name__ == "__main__":
    # main()
    main_graph.get_graph().draw_mermaid_png(output_file_path="./graph.png")   