## 一、RAG 的基本概念

**RAG（Retrieval-Augmented Generation）** 是一种将**信息检索**与**大语言模型生成**相结合的技术架构。其核心思想是：在 LLM 生成答案之前，先从外部知识库中检索相关文档片段，将这些片段作为上下文注入 prompt，从而让模型基于“有据可查”的信息生成回答。

**解决的问题**：

- LLM 知识截止（knowledge cutoff）：当 LLM 返回的信息与模型的训练数据相比过时时。每个基础模型都有知识截止，这意味着其知识仅限于训练时可用的数据。
- 幻觉（hallucination）：当模型自信地做出错误反应时，就会发生幻觉。
- 私有/领域知识无法直接注入模型：可能存在敏感信息泄露风险。
- 可能无法追溯答案来源·



## 二、RAG 的大致流程（Pipeline）

![image-20261213164842414](C:\Users\ASUS\AppData\Roaming\Typora\typora-user-images\image-20261213164842414.png)

**一.数据准备与知识库构建**：

​	**收集数据**：首先，需要收集与问答系统相关的各种数据，这些数据可以来自文档、网页、数据库等多种来源。

​	**数据清洗**：对收集到的数据进行清洗，去除噪声、重复项和无关信息，确保数据的质量和准确性。

​	**知识库构建**：将清洗后的数据构建成知识库。这通常包括将文本分割成较小的片段（chunks），使用文本嵌入模型（如GLM）将这些片段转换成向量，并将这些向量、原文和metadata存储在向量数据库（如FAISS、Milvus等）中。



**二.检索模块设计：**

​	**问题向量化**：当用户输入查询问题时，使用相同的文本嵌入模型将问题转换成向量。

​	**相似度检索**：在向量数据库中检索与问题向量最相似的知识库片段（chunks）。这通常通过计算向量之间的相似度（如余弦相似度）来实现。

​	**结果排序**：根据相似度得分对检索到的结果进行排序，选择最相关的片段作为后续生成的输入。



**三.生成模块设计：**

​	**上下文融合**：将检索到的相关片段与原始问题合并，形成更丰富的上下文信息。

​	**大语言模型生成**：使用大语言模型（如QWEN2）基于上述上下文信息生成回答。大语言模型会学习如何根据检索到的信息来生成准确、有用的回答。



## 三、基于langchain搭建一个完整的RAG系统

文档加载器：从许多不同的来源加载文档。
文档转换器：分割文档，删除多余的文档等。
文本词嵌入模型：采取非结构化文本，并把它变成一个浮点数的列表 矢量存储：存储和搜索嵌入式数据。
向量存储：存储和搜索embedding数据。
检索器：查询你的数据。



### 1.文档加载

#### 1.1.1`PyPDFLoader`：

```
from langchain_community.document_loaders import PyPDFLoader
```

**加载粒度**：**按页加载**，PDF 的每一页生成一个 `Document` 对象。

**输出结构**：

```
Document(
    page_content="第1页的文本内容...",
    metadata={
        "source": "xxx.pdf",
        "page": 0, 
        ...
    }
)
```

**特点**：

- 简单轻量，适合快速加载 PDF
- **只提取纯文本**，不保留版面结构（标题层级、表格、列表等都会被打平为纯文本）
- 扫描版 PDF（图片型）无法提取文字，需要 OCR 配合



#### 1.1.2`UnstructuredWordDocumentLoader`：

```
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
```

**加载粒度**：由 `mode` 参数控制，有三种模式：

| 模式       | 粒度                      | 说明                                  |
| :--------- | :------------------------ | :------------------------------------ |
| `single`   | 整个文档                  | 全部内容合成一个 `Document`           |
| `elements` | 段落/标题/列表/表格等元素 | 每个元素一个 `Document`，保留语义边界 |
| `paged`    | 按页                      | 按页面区分内容                        |

**输出结构（`elements` 模式）**：

```
Document(
    page_content="段落文本...",
    metadata={
        "source": "xxx.docx",
        "category": "Title",        # 元素类型
        "element_id": "abc123",     # 元素唯一ID
        "filename": "xxx.docx",
        "page_number": 1,
        ...
    }
)
```

`category` 常见值：`Title`、`NarrativeText`、`ListItem`、`Table`、`Header`、`Footer`、`PageNumber` 等。

一般需要清洗过滤的对象：

![image-20261213184709568](C:\Users\ASUS\AppData\Roaming\Typora\typora-user-images\image-20261213184709568.png)

**特点**：

- **保留文档结构**（标题层级、段落分隔、列表、表格等）
- 解析质量依赖 `unstructured` 库，较重（依赖多，安装体积大）
- 适合需要结构化信息的 RAG 场景，便于后续按 `category` 过滤或做语义分块

#### 1.2数据清洗

我们期望知识库的数据尽量是有序的、优质的、精简的，因此我们要删除低质量的、甚至影响理解的文本数据。我们可以使用正则匹配来去掉HTML、URL、邮箱、电话、异常字符等，同时还需要处理记载进来的文档中的一些大的异常的换行符号。
（数据清洗没有固定规范）

**(1)**基于正则化的数据清洗：

```
from langchain_community.document_loaders import PyMuPDFLoader
import re

loader = PyMuPDFLoader(r"./car_info.pdf")
documents = loader.load()

# 清洗文本（在分割前）
def clean_pdf_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    ......
```

**(2)**基于`jio.clean_text`综合清洗函数

```
import jionlp as jio

cleaned_documents = []
for doc in documents:
    cleaned_content = jio.clean_text(doc.page_content)
    cleaned_documents.append(Document(
        page_content=cleaned_content,
        metadata=doc.metadata
    ))
```

`jionlp` 库的核心作用是作为 PDF 文本清洗流水线的**第一道工序**，负责去除那些与正文内容无关的“噪声”（HTML 标签，异常字符，特定信息：URL 链接、E-mail 地址、电话号码等），为后续基于正则的精细排版清洗减轻负担。



### 2.文本分割

​    	由于单个文档的长度往往会超过模型支持的上下文，导致检索得到的知识太长超出模型的处理能力，因此，在构建向量知识库的过程中，我们往往需要对文档进行分割，将单个文档按长度或者按固定的规则分割成若干个 chunk，然后将每个 chunk 转化为词向量，存储到向量数据库中。

```
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    # 设置分隔符，这里使用 ".!?" 来匹配句子结束符号
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    # 设置每个片段的最大长度 chunk_size 一般根据文档内容或大小来设置,
    chunk_size=500,
    # 设置每个片段之间的重叠字符数量   chunk_overlap = chunk_size * 10% 或 15%
    chunk_overlap=75,
    # 设置是否长内容优先
    length_function=len
)
```



### 3.向量存储

#### 3.1文本嵌入

**利用 Embedding 模型，把分割好的 chunk 转化成向量。**
（此embedding模型需要与用户查询时使用的embedding模型相同）

```
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model=...,base_url=...)
```

#### 3.2向量存储(milvus向量库)

##### 3.2.1 embeddings储存 稠密向量，向量相似度匹配，语义检索

```
from langchain_milvus import Milvus

vector= Milvus.from_documents(  
    documents=split_docs,    ##from_text第一个元素是text，接收List[str]
    embedding=embeddings,
    connection_args={
        "uri": "http://192.168.2.197:19530"    ##连接 Milvus
    },
    collection_name="travel_knowledge_base",   ##指定集合名
    enable_dynamic_field=True     ##允许动态字段

)
```

需要注意区分 Milvus.from_documents 和 Milvus.from_text。



##### 3.2.2 **BM25 全文检索**，生成**稀疏向量**，关键字检索

```
vector = Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": "http://192.168.1.105:19530"},
    collection_name="car_info",
    drop_old=False,
)
```

| builtin_function=BM25BuiltInFunction(...) | Milvus 内置的 BM25 全文检索，生成稀疏向量（关键词检索） |
| ----------------------------------------- | ------------------------------------------------------- |
| `analyzer_params={"type": "chinese"}`     | BM25 用中文分词器处理文本                               |
| `vector_field=["dense", "sparse"]`        | 声明 collection 有两个向量字段：稠密 + 稀疏             |

**每个 chunk 会被同时编码成两份**：

- 稠密向量（Embedding 模型）→ 语义相似
- 稀疏向量（BM25）→ 关键词匹配



embeddings 与 BM25两者搭配实现混合检索。



### 4.用户提问，检索结果

调用创建好的 Milvus库 

```
vector = Milvus(
    embedding_function=embeddings,
    connection_args={
        "uri": "http://192.168.2.197:19530"
    },
    collection_name="travel_knowledge_base"
)
```

包装成一个检索器，每次取相似度前2的chunk

```
retriever = vector.as_retriever(search_kwargs={"k": 2})

res = retriever.invoke("峨眉山有哪些景点？")
```

res返回**Top-2 最相似 chunk 组成的列表**，类型是 `List[Document]`。`res` 只是上下文素材，需要拼进 Prompt 模板后才发给 LLM。

```
res = [
    Document(
        page_content=原文...
        metadata={
            "source": "峨眉山讲解词.docx",
            "category": "NarrativeText",
            ...
        }
    ),
    Document(
        page_content=原文...
        metadata={...}
    )
]
```



开启混合检索

```
retriever = vector.as_retriever(
    search_type="hybrid",
    search_kwargs={
        "k": 2,
        "hybrid_search": {
            "dense_weight": 0.7,   # 稠密向量（语义）权重
            "sparse_weight": 0.3,  # 稀疏向量（BM25关键词）权重
        }
    }
)
```



### 5.LLM生成回复

把检索器包装成 Agent 可调用工具

```
create_retriever_tool

retriever = vector.as_retriever(search_kwargs={"k": 2})
retriever_tool = create_retriever_tool(
    retriever,
    name="travel_knowledge_base",
    description="当你搜索旅游相关的知识的时候你就可以调用该工具查询旅游知识库"
)

agnent = create_agent(
    tools=[retriever_tool],
    model=llm,
)

res = agnent.invoke({"messages": [("user", "峨眉山有哪些景点？")]})
```

