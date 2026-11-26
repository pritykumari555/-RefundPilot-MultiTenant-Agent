import os
import json
from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, Filter, FieldCondition, MatchValue
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

app = FastAPI(title="RefundPilot - Multi-Tenant Agentic SaaS (Groq Powered)")

# 1. Setup Local Embeddings (No extra API key needed) & Qdrant Vector DB
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

qdrant_client = QdrantClient(":memory:")
collection_name = "multi_tenant_policies"

# all-MiniLM-L6-v2 ka vector size 384 hota hai
qdrant_client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=collection_name,
    embedding=embeddings,
)

# Alag-alag Tenants (Companies) ki alag policies
policy_docs = [
    Document(
        page_content="TechKart Return Policy: Electronics can only be refunded within 7 days of delivery.",
        metadata={"tenant_id": "techkart"}
    ),
    Document(
        page_content="StyleHub Return Policy: Clothing and footwear can be refunded within 15 days of delivery.",
        metadata={"tenant_id": "stylehub"}
    ),
]
vector_store.add_documents(policy_docs)

# 2. Multi-Tenant Isolated Order Database
tenant_orders_db = {
    "techkart": {
        "ORD101": {"item": "Wireless Headphones", "days_since_delivery": 3, "status": "DELIVERED", "amount": 2499},
        "ORD102": {"item": "Smart Watch", "days_since_delivery": 10, "status": "DELIVERED", "amount": 4999},
    },
    "stylehub": {
        "ORD201": {"item": "Running Shoes", "days_since_delivery": 10, "status": "DELIVERED", "amount": 1999},
        "ORD202": {"item": "Denim Jacket", "days_since_delivery": 20, "status": "DELIVERED", "amount": 3499},
    }
}

# 3. Dynamic Tenant-Scoped Tool Factory
def get_tenant_tools(tenant_id: str):
    
    @tool
    def search_tenant_policy_rag(query: str) -> str:
        """Searches Qdrant vector DB strictly filtered by the active tenant's policy documents."""
        tenant_filter = Filter(
            must=[FieldCondition(key="metadata.tenant_id", match=MatchValue(value=tenant_id))]
        )
        results = vector_store.similarity_search(query, k=2, filter=tenant_filter)
        if not results:
            return "No return policy found for this company."
        return "\n".join([doc.page_content for doc in results])

    class OrderInput(BaseModel):
        order_id: str = Field(description="The Order ID, e.g., ORD101")
        action: Literal["CHECK", "REFUND"] = Field(description="CHECK to view order, REFUND to initiate refund")

    @tool(args_schema=OrderInput)
    def manage_tenant_order_db(order_id: str, action: str) -> str:
        """Checks or updates order status strictly within the current tenant's isolated database."""
        tenant_db = tenant_orders_db.get(tenant_id, {})
        order = tenant_db.get(order_id.upper())
        
        if not order:
            return f"Order {order_id} not found for tenant '{tenant_id}'."

        if action == "CHECK":
            return json.dumps(order)

        if action == "REFUND":
            if order["status"] == "REFUND_INITIATED":
                return f"Refund already initiated for {order_id}."
            
            order["status"] = "REFUND_INITIATED"
            return f"SUCCESS [{tenant_id.upper()}]: Refund of ₹{order['amount']} initiated for {order_id} ({order['item']})."

    return [search_tenant_policy_rag, manage_tenant_order_db]

# 4. Initialize Groq LLM (Tool calling ke liye llama-3.3-70b-versatile sabse reliable hai)
base_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

class ChatRequest(BaseModel):
    message: str

# 5. Multi-Tenant Endpoint
@app.post("/api/support-agent")
async def support_agent(
    req: ChatRequest,
    x_tenant_id: str = Header(..., description="Tenant ID: 'techkart' or 'stylehub'")
):
    tenant_id = x_tenant_id.lower().strip()
    if tenant_id not in tenant_orders_db:
        raise HTTPException(status_code=404, detail=f"Invalid Tenant ID '{tenant_id}'. Use 'techkart' or 'stylehub'.")

    try:
        tools = get_tenant_tools(tenant_id)
        tools_by_name = {t.name: t for t in tools}
        llm_with_tools = base_llm.bind_tools(tools)

        messages = [HumanMessage(content=req.message)]
        agent_steps = list()

        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        while response.tool_calls:
            for tool_call in response.tool_calls:
                agent_steps.append(f"[{tenant_id}] Tool: {tool_call['name']} | Args: {tool_call['args']}")
                selected_tool = tools_by_name[tool_call["name"]]
                tool_result = selected_tool.invoke(tool_call["args"])
                messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"]))

            response = await llm_with_tools.ainvoke(messages)
            messages.append(response)

        return {
            "tenant": tenant_id,
            "reply": response.content,
            "agent_reasoning_steps": agent_steps,
            "tenant_db_snapshot": tenant_orders_db[tenant_id],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
