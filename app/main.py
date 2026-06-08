import os
import uuid
import asyncio
from typing import Dict, Any, List
from fastapi import FastAPI, BackgroundTasks, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Import agent workflow definition and logs queue
import app.agent as agent
# Import ingest method for dynamic ingestion
from ingest import ingest_documents, ensure_directories

load_dotenv()

# FastAPI application initialize chestunnam
app = FastAPI(
    title="Multi-Agent RAG Research Assistant",
    description="FastAPI backend with streaming logs and LangGraph execution orchestration."
)

# CORS middleware add chestunnam frontend requests reject avvakunda undataniki
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# SSE Connection stream log queues tracking pool
log_queues = []

# Simple in-memory conversation store keyed by session_id - multi-turn memory kosam
# Session wise chat history maintain chestundi across multiple queries
conversation_store: Dict[str, list] = {}

# Dynamic event loop check handles reference setup
loop = None

@app.on_event("startup")
async def startup_event():
    """
    Server modalaina ventane, running loop configuration select chestundi.
    Idi synchronous thread callbacks nundi event push cheyadaniki use chestham.
    """
    global loop
    loop = asyncio.get_running_loop()
    print("FastAPI backend dynamic startup checks verified!")

def setup_log_interception():
    """
    Agent trigger logs direct ga user UI sse connection queue and active logs collector update list push chestundi.
    """
    original_add_log = agent.add_log
    
    def custom_add_log(msg: str):
        # Original terminal print update log list logic execute
        original_add_log(msg)
        
        # All active client sse queues loop inside registers push notifications thread safe ga
        if loop:
            for q in log_queues:
                try:
                    # call_soon_threadsafe runs thread-safe method push log dynamically from worker thread
                    loop.call_soon_threadsafe(q.put_nowait, msg)
                except Exception as e:
                    print(f"SSE Log push error: {e}")
                    
    agent.add_log = custom_add_log

setup_log_interception()

# 1. SERVER-SENT EVENTS (SSE) STREAM FOR AGENT LOGS
@app.get("/api/logs")
async def sse_logs_stream(request: Request):
    """
    Web client ki Server-Sent Events link open chestundi.
    Agent node progress print ayye details terminal nundi browser dynamic console view clear ga stream chestundi.
    """
    client_queue = asyncio.Queue()
    log_queues.append(client_queue)
    
    async def log_generator():
        try:
            # Welcome handshake message client sse setup test metrics kosam
            yield f"data: [System] Log stream connection established. Ready.\n\n"
            
            while True:
                # Browser closed check logic
                if await request.is_disconnected():
                    break
                    
                # Queue updates listen chestunnam
                try:
                    # 10 seconds check block check disconnect loops clear
                    log_msg = await asyncio.wait_for(client_queue.get(), timeout=10.0)
                    yield f"data: {log_msg}\n\n"
                except asyncio.TimeoutError:
                    # Keeping connection alive with a ping
                    yield f"data: [Ping] Keep-alive packet.\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            # Cleaning queue references when connection closed
            if client_queue in log_queues:
                log_queues.remove(client_queue)
                
    return StreamingResponse(log_generator(), media_type="text/event-stream")

# 2. RUN QUERY PROCESS ENDPOINT
@app.post("/api/query")
async def run_query(payload: Dict[str, Any], background_tasks: BackgroundTasks):
    """
    User user query submit chesthe, ee API point invoke dynamic state processing initiate chestundi.
    Multi-Agent architecture checks execute direct response evaluation model checks returns.
    Session-based conversation history track chestundi multi-turn memory support kosam.
    """
    query = payload.get("query", "")
    if not query.strip():
        return JSONResponse(status_code=400, content={"error": "Query cannot be empty"})

    # Session ID extract cheyyali - client nundi vasthe use chestham, lekapothe new UUID generate chestham
    session_id = payload.get("session_id") or str(uuid.uuid4())

    # Conversation history lookup from in-memory store - session ki previous turns retrieve chestham
    if session_id not in conversation_store:
        conversation_store[session_id] = []
    history = conversation_store[session_id]
        
    # Checking API key checks
    if not os.getenv("GROQ_API_KEY"):
        return JSONResponse(
            status_code=500, 
            content={"error": "GROQ_API_KEY environment variable is not configured. Config verify!"}
        )

    # Executing LangGraph process chain dynamically (uses sync executor in backend thread to avoid freezing API)
    # run_in_executor allows running blocking operations (like embeddings & LLM requests) without blocking uvicorn loop
    loop_active = asyncio.get_running_loop()
    
    try:
        agent.add_log(f"[App] API processing query trigger start: '{query}' (session: {session_id[:8]}...)")
        # Run graph in background thread executor - conversation history pass chestham multi-turn context kosam
        import functools
        final_state = await loop_active.run_in_executor(
            None, 
            functools.partial(agent.run_research_assistant, query, conversation_history=history)
        )
        
        # Response answer extract chestham conversation store update kosam
        answer_text = final_state.get("synthesized_answer", "")

        # Conversation history lo current turn append chestham - user query and assistant response
        conversation_store[session_id].append({"role": "user", "content": query})
        conversation_store[session_id].append({"role": "assistant", "content": answer_text})

        # Checking guardrail blocking
        if final_state.get("guardrail_status") != "passed":
            return {
                "success": False,
                "status": final_state.get("guardrail_status"),
                "reason": final_state.get("guardrail_reason"),
                "answer": answer_text,
                "evaluation_scores": {"faithfulness": 0.0, "relevance": 0.0, "precision": 0.0},
                "session_id": session_id
            }
            
        return {
            "success": True,
            "status": "completed",
            "answer": answer_text,
            "route": final_state.get("route"),
            "evaluation_scores": final_state.get("evaluation_scores"),
            "retrieved_docs": final_state.get("retrieved_docs", []),
            "web_results": final_state.get("web_results", []),
            "image_results": final_state.get("image_results", []),
            "session_id": session_id
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to execute agent workflow: {str(e)}"})

# 3. TRIGGER RE-INGESTION ENDPOINT
@app.post("/api/ingest")
async def run_ingest(background_tasks: BackgroundTasks):
    """
    Documents re-ingestion sequence backend execution launch check trigger chestundi.
    ChromaDB recreate parameters reload chestundi context parsing update kosam.
    """
    def run_pipeline():
        try:
            agent.add_log("[Ingestion] Folder scan started manually by API request...")
            ingest_documents()
            agent.add_log("[Ingestion] Complete! New index vector keys and BM25 database updated.")
        except Exception as e:
            agent.add_log(f"[Ingestion] ERROR: Ingestion failed: {e}")
            
    background_tasks.add_task(run_pipeline)
    return {"status": "started", "message": "Document ingestion thread has been scheduled to run."}

# 4. GET DOCUMENTS LIST ENDPOINT
@app.get("/api/documents")
async def get_documents():
    """
    Documents folder scanning checks output directories files return chestundi UI updates display check kosam.
    """
    ensure_directories()
    files_list = []
    
    # scan for files in documents directory
    for root, dirs, files in os.walk("documents"):
        for file in files:
            if not file.startswith("."): # ignore hidden files like .DS_Store
                file_path = os.path.join(root, file)
                stat = os.stat(file_path)
                files_list.append({
                    "name": file,
                    "size_bytes": stat.st_size,
                    "path": file_path
                })
                
    return {"documents": files_list}

# Setup directory structure validation
os.makedirs("app/static", exist_ok=True)

# Mount Static Files (Mount point must be at the end to allow API routing verification matching)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
