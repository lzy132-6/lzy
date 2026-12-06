import json
import os
from typing import TypedDict, Literal, Annotated
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages, AnyMessage
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# ==========================================
# 1. 初始化模型 & 数据库配置
# ==========================================
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

model = ChatOpenAI(
    model="qwen4-max",
    api_key=cfg["api_key"],
    base_url=cfg["base_url"],
    extra_body={"enable_thinking": False}
)

# 数据库连接串从 config.json 读取
DB_URI = cfg["db_uri"]

engine = create_engine(
    DB_URI,
    pool_pre_ping=True,      # 连接前 ping，防止 MySQL 8 小时断连
    pool_recycle=3600,       # 每小时回收连接
    future=True,
)


def init_db():
    """初始化 MySQL 表并插入测试数据（幂等）"""
    try:
        with engine.begin() as conn:   # begin() 自动 commit/rollback
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS employees (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(50) NOT NULL,
                    department VARCHAR(50) NOT NULL,
                    salary INT NOT NULL,
                    hire_date DATE NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """))
            count = conn.execute(text("SELECT COUNT(*) FROM employees")).scalar()
            if count == 0:
                conn.execute(text("""
                    INSERT INTO employees (name, department, salary, hire_date) VALUES
                    ('张三', '技术部', 15000, '2020-05-10'),
                    ('李四', '销售部', 12000, '2021-08-15'),
                    ('王五', '技术部', 18000, '2019-03-20')
                """))
                print("✅ MySQL 测试数据库初始化完成，已插入测试数据。")
            else:
                print(f"✅ MySQL 表 employees 已存在，当前 {count} 条记录。")
    except SQLAlchemyError as e:
        print(f"❌ 数据库初始化失败：{e}")
        raise


init_db()


# ==========================================
# 2. 定义主图状态 (State)
# ==========================================
class SQLState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    schema_info: str
    sql_query: str
    sql_error: str
    sql_result: str
    permission_status: str
    final_answer: str
    retry_count: int


# ==========================================
# 3. 定义结构化输出模型
# ==========================================
class PermissionResult(BaseModel):
    status: Literal["pass", "deny"] = Field(description="pass 表示允许查询，deny 表示包含敏感操作被拒绝")
    reason: str = Field(description="拒绝的理由")


# ==========================================
# 4. 定义各个节点 (Nodes)
# ==========================================

def check_intent_permission(state: SQLState):
    print("\n--- [1] 意图/权限校验 ---")
    user_question = state["messages"][-1].content

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个安全审查员。判断用户的查询请求是否包含恶意修改操作"
                   "（如 DELETE, DROP, UPDATE, INSERT, ALTER, TRUNCATE）。"
                   "如果包含，返回 deny；如果是常规的查询请求，返回 pass。"),
        ("human", "{question}")
    ])
    chain = prompt | model.with_structured_output(PermissionResult)
    result = chain.invoke({"question": user_question})

    if result.status == "deny":
        print(f"拦截：{result.reason}")
        return {"permission_status": "deny", "final_answer": f"抱歉，请求被拦截：{result.reason}"}

    print("权限校验通过")
    return {"permission_status": "pass", "question": user_question}


def retrieve_schema(state: SQLState):
    print("\n--- [2] Schema 检索 ---")
    schema = """
    表名: employees (MySQL)
    字段:
    - id (INT): 员工ID，自增主键
    - name (VARCHAR(50)): 员工姓名
    - department (VARCHAR(50)): 部门名称
    - salary (INT): 薪水
    - hire_date (DATE): 入职日期，格式如 '2020-05-10'
    """
    return {"schema_info": schema}


def generate_sql(state: SQLState):
    print("\n--- [3] SQL 生成 ---")

    error_feedback = (
        f"\n\n注意！上次生成的 SQL 存在错误：\n{state.get('sql_error')}\n"
        f"请根据错误信息重新生成正确的 SQL。"
        if state.get("sql_error") else ""
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"你是一个 SQL 专家。请根据以下 MySQL 表结构，生成标准的 MySQL 查询语句。\n"
         f"表结构：{state['schema_info']}{error_feedback}\n"
         f"请只输出 SQL 语句本身，不要包含 ```sql 等 Markdown 标记，"
         f"也不要输出除 SELECT 以外的任何语句。"),
        ("human", "{question}")
    ])
    chain = prompt | model
    res = chain.invoke({"question": state["question"]})

    sql = res.content.replace("```sql", "").replace("```", "").strip()
    print(f"生成的 SQL: {sql}")
    return {"sql_query": sql, "sql_error": ""}


def validate_sql(state: SQLState):
    print("\n--- [4] 多层 SQL 校验 ---")
    sql = state["sql_query"].lower().strip()

    if not sql.startswith("select"):
        return {"sql_error": "错误：这必须是一个 SELECT 查询。",
                "retry_count": state.get("retry_count", 0) + 1}
    if "employees" not in sql:
        return {"sql_error": "错误：查询必须包含 employees 表。",
                "retry_count": state.get("retry_count", 0) + 1}

    # 额外安全兜底：禁止多语句
    if ";" in sql.rstrip(";"):
        return {"sql_error": "错误：不允许多条 SQL 语句。",
                "retry_count": state.get("retry_count", 0) + 1}

    print("SQL 语法校验通过")
    return {"sql_error": ""}


def execute_sql(state: SQLState):
    print("\n--- [5] EXPLAIN + 执行 (真实查询 MySQL) ---")
    sql = state["sql_query"]

    try:
        with engine.connect() as conn:
            # 可选：先 EXPLAIN 看执行计划（失败不阻断）
            try:
                conn.execute(text(f"EXPLAIN {sql}"))
            except SQLAlchemyError:
                pass

            result = conn.execute(text(sql))
            rows = [dict(row._mapping) for row in result]

            if not rows:
                print("执行结果: 空数据")
                return {"sql_result": "[]"}

            print(f"执行结果: {rows}")
            return {"sql_result": str(rows)}

    except SQLAlchemyError as e:
        print(f"数据库执行报错: {e}")
        return {
            "sql_error": f"数据库执行报错：{str(e)}",
            "retry_count": state.get("retry_count", 0) + 1
        }


def validate_result(state: SQLState):
    print("\n--- [6] 结果校验 ---")
    result = state.get("sql_result", "")

    if result == "[]":
        error_msg = "查询结果为空。可能是条件过于严格，请调整查询条件重新生成 SQL。"
        print(error_msg)
        return {
            "sql_error": error_msg,
            "retry_count": state.get("retry_count", 0) + 1
        }

    print("结果校验通过")
    return {"sql_error": ""}


def generate_answer(state: SQLState):
    print("\n--- [7] 自然语言回答 ---")

    if state.get("sql_result") == "[]":
        return {"final_answer": "抱歉，数据库中没有找到符合您条件的数据。"}

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个数据分析助手。请根据用户的问题和数据库查询结果，"
                   "用自然语言组织一段友好、准确的回答。"),
        ("human", "用户问题：{question}\n查询结果：{result}")
    ])
    chain = prompt | model
    res = chain.invoke({"question": state["question"], "result": state["sql_result"]})
    return {"final_answer": res.content}


# ==========================================
# 5. 路由判断函数 (Conditional Edges)
# ==========================================

def route_after_permission(state: SQLState):
    if state.get("permission_status") == "deny":
        return END
    return "retrieve_schema"


def route_after_validation(state: SQLState):
    if state.get("sql_error"):
        if state.get("retry_count", 0) >= 3:
            print("⚠️ SQL 生成重试超过限制，强制结束")
            return "generate_answer"
        return "generate_sql"
    return "execute_sql"


def route_after_execution(state: SQLState):
    if state.get("sql_error"):
        if state.get("retry_count", 0) >= 3:
            print("⚠️ 数据库执行重试超过限制，强制结束")
            return "generate_answer"
        return "generate_sql"
    return "validate_result"


def route_after_result_check(state: SQLState):
    if state.get("sql_error"):
        if state.get("retry_count", 0) >= 3:
            print("⚠️ 结果校验重试超过限制，直接生成最终回答")
            return "generate_answer"
        return "generate_sql"
    return "generate_answer"


# ==========================================
# 6. 构建图
# ==========================================
builder = StateGraph(SQLState)

builder.add_node("check_permission", check_intent_permission)
builder.add_node("retrieve_schema", retrieve_schema)
builder.add_node("generate_sql", generate_sql)
builder.add_node("validate_sql", validate_sql)
builder.add_node("execute_sql", execute_sql)
builder.add_node("validate_result", validate_result)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "check_permission")
builder.add_conditional_edges("check_permission", route_after_permission,
                              {"retrieve_schema": "retrieve_schema", END: END})
builder.add_edge("retrieve_schema", "generate_sql")
builder.add_edge("generate_sql", "validate_sql")
builder.add_conditional_edges("validate_sql", route_after_validation, {
    "generate_sql": "generate_sql",
    "execute_sql": "execute_sql",
    "generate_answer": "generate_answer"
})
builder.add_conditional_edges("execute_sql", route_after_execution, {
    "generate_sql": "generate_sql",
    "validate_result": "validate_result",
    "generate_answer": "generate_answer"
})
builder.add_conditional_edges("validate_result", route_after_result_check, {
    "generate_sql": "generate_sql",
    "generate_answer": "generate_answer"
})
builder.add_edge("generate_answer", END)

graph = builder.compile()


# ==========================================
# 7. 运行
# ==========================================
def main():
    print("欢迎使用 SQL 查询 Agent (输入 'q' 退出)")
    while True:
        user_input = input("\n请输入你的问题：")
        if user_input.lower() == 'q':
            break

        inputs = {
            "messages": [HumanMessage(content=user_input)],
            "retry_count": 0
        }
        final_state = graph.invoke(inputs)

        print("\n================ 最终结果 ================")
        print(final_state.get("final_answer", "无结果"))
        print("==========================================")


if __name__ == "__main__":
    main()