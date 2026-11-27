from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uuid
import uvicorn
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

app = FastAPI()
templates = Jinja2Templates(directory=r"1127-project\templates")

# 初始化模型
model = ChatOpenAI(
    model="qwen3.5:9b",
    api_key="111",
    base_url="http://localhost:11434/v1",
    temperature=0.5,
    max_tokens=1000,
    top_p=0.9,
    extra_body={"enable_thinking": False},
)

SYSTEM_PROMPT = "你是一个聊天助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语"

# 会话存储：{session_id: [messages]}
# 生产环境建议用 Redis
sessions: dict[str, List] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    session_id: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """对话接口"""
    # 取或新建会话
    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = [SystemMessage(content=SYSTEM_PROMPT)]

    history = sessions[session_id]

    # 追加用户消息
    history.append(HumanMessage(content=req.message))

    try:
        # 调用模型
        res = model.invoke(history)
        reply = res.content
        # 追加 AI 回复
        history.append(AIMessage(content=reply))
    except Exception as e:
        return ChatResponse(reply=f"[出错啦] {e}", session_id=session_id)

    return ChatResponse(reply=reply, session_id=session_id)


@app.post("/reset/{session_id}")
async def reset(session_id: str):
    """重置会话"""
    sessions.pop(session_id, None)
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)