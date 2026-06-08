// 1. Initial configuration constants setup
const API_BASE = window.location.origin;

// DOM Elements selection selectors logic map
const documentsList = document.getElementById("documents-list");
const reingestBtn = document.getElementById("reingest-btn");
const ingestIcon = document.getElementById("ingest-icon");
const chatForm = document.getElementById("chat-input-form");
const queryInput = document.getElementById("query-input");
const chatMessagesContainer = document.getElementById("chat-messages-container");
const sendQueryBtn = document.getElementById("send-query-btn");
const currentAgentBadge = document.getElementById("current-agent-badge");
const terminalLogsContainer = document.getElementById("terminal-logs-container");
const clearLogsBtn = document.getElementById("clear-logs-btn");
const routeDisplay = document.getElementById("route-display");
const sseStatusText = document.getElementById("sse-status-text");

// Metrics display elements selectors map
const scoreFaithfulness = document.getElementById("score-faithfulness");
const scoreRelevance = document.getElementById("score-relevance");
const scorePrecision = document.getElementById("score-precision");
const circleFaithfulness = document.getElementById("metric-faithfulness-circle");
const circleRelevance = document.getElementById("metric-relevance-circle");
const circlePrecision = document.getElementById("metric-precision-circle");
const sourcesContainer = document.getElementById("sources-container");

// SSE EventSource instance variable setup
let logsEventSource = null;

// Session tracking variable - multi-turn conversation memory kosam
// currentSessionId null aithe new session start avthundi, otherwise existing session continue avthundi
let currentSessionId = null;

// 2. Initial setup functions trigger on load
document.addEventListener("DOMContentLoaded", () => {
    loadDocuments();
    connectLogsSSE();
    
    // Bind Event listeners click actions
    reingestBtn.addEventListener("click", triggerFolderIngestion);
    clearLogsBtn.addEventListener("click", clearTerminalLogs);
    chatForm.addEventListener("submit", handleChatSubmit);

    // New Chat button handler - session reset chesi new conversation start chestundi
    const newChatBtn = document.getElementById("new-chat-btn");
    if (newChatBtn) {
        newChatBtn.addEventListener("click", handleNewChat);
    }
});

// 3. SERVER-SENT EVENTS CONNECTION FOR REAL-TIME AGENT LOGS
function connectLogsSSE() {
    """
    SSE stream connect chestundi backend terminal messages direct ga read cheyadaniki.
    EventSource API vadi logs changes check loop run avthundi backend connection dynamically.
    """;
    if (logsEventSource) {
        logsEventSource.close();
    }
    
    const sseUrl = `${API_BASE}/api/logs`;
    console.log(`SSE path connecting: ${sseUrl}`);
    logsEventSource = new EventSource(sseUrl);
    
    logsEventSource.onopen = () => {
        sseStatusText.textContent = "Logs Stream Connected";
        sseStatusText.previousElementSibling.className = "status-dot green";
    };
    
    logsEventSource.onmessage = (event) => {
        const logLine = event.data;
        if (logLine && !logLine.includes("[Ping]")) {
            appendTerminalLine(logLine);
        }
    };
    
    logsEventSource.onerror = (error) => {
        console.error("SSE stream error connection failed, reconnecting in 5s...", error);
        sseStatusText.textContent = "Logs Stream Disconnected (Retrying)";
        sseStatusText.previousElementSibling.className = "status-dot";
        // Attempt reconnection after 5 seconds automatically
        setTimeout(connectLogsSSE, 5000);
    };
}

// 4. LOG PROCESSING AND LOGS TERMINAL COLOUR STYLING
function appendTerminalLine(line) {
    """
    Log values strings and prefixes analyze chesi corresponding visual styling map chestundi.
    Auto scrolls the terminal component down immediately for tracking.
    """;
    const lineDiv = document.createElement("div");
    lineDiv.className = "terminal-line";
    
    // Clean string representation check
    let cleanLine = line;
    
    // Check prefixes for custom coloring matching backend logger
    if (line.includes("[System]")) {
        lineDiv.classList.add("system-line");
    } else if (line.includes("[Router]")) {
        lineDiv.classList.add("router-line");
        
        // Extract routing decision match dynamically to update route display badge
        const routeMatch = line.match(/Routed query to '([^']+)'/i) || line.match(/Chosen Route: '([^']+)'/i);
        if (routeMatch && routeMatch[1]) {
            updateRouteBadge(routeMatch[1].toUpperCase());
        }
    } else if (line.includes("[Retrieval]") || line.includes("Retriever Node") || line.includes("Retrieval Agent")) {
        lineDiv.classList.add("retriever-line");
    } else if (line.includes("[Web Search]") || line.includes("Web Search Agent")) {
        lineDiv.classList.add("web-line");
    } else if (line.includes("[Visual]") || line.includes("Visual Q&A")) {
        lineDiv.classList.add("vqa-line");
    } else if (line.includes("[Synthesis]") || line.includes("Synthesizer Node") || line.includes("Synthesis Agent")) {
        lineDiv.classList.add("synthesis-line");
    } else if (line.includes("Guardrail") || line.includes("PII") || line.includes("Blocked")) {
        lineDiv.classList.add("guardrail-line");
    } else if (line.includes("[Evaluator]") || line.includes("Evaluator:") || line.includes("Evaluation Scores")) {
        lineDiv.classList.add("eval-line");
    }
    
    lineDiv.textContent = cleanLine;
    terminalLogsContainer.appendChild(lineDiv);
    
    // Auto Scroll bottom view
    terminalLogsContainer.scrollTop = terminalLogsContainer.scrollHeight;
    
    // Sync UI indicators based on active logs messages
    if (line.includes("Router Node") || line.includes("Router:")) {
        currentAgentBadge.textContent = "Agent: Routing Query";
    } else if (line.includes("Retriever Node") || line.includes("Retrieval Agent:")) {
        currentAgentBadge.textContent = "Agent: Index Search";
    } else if (line.includes("Web Search Node") || line.includes("Web Search Agent:")) {
        currentAgentBadge.textContent = "Agent: Web Search";
    } else if (line.includes("Visual Q&A Node") || line.includes("Visual Q&A Agent:")) {
        currentAgentBadge.textContent = "Agent: SmolVLM2 Analysis";
    } else if (line.includes("Synthesizer Node") || line.includes("Synthesis Agent:")) {
        currentAgentBadge.textContent = "Agent: Synthesizing Answer";
    } else if (line.includes("Output Guardrails") || line.includes("Output Guardrail")) {
        currentAgentBadge.textContent = "Agent: Security Validation";
    } else if (line.includes("Evaluator Node") || line.includes("Evaluator:")) {
        currentAgentBadge.textContent = "Agent: Evaluating Performance";
    } else if (line.includes("finished successfully!")) {
        currentAgentBadge.textContent = "Agent: Idle";
        // Refresh document list after ingestion finished checks
        if (line.includes("New index vector keys")) {
            loadDocuments();
            ingestIcon.classList.remove("spin");
            reingestBtn.disabled = false;
        }
    }
}

function clearTerminalLogs() {
    terminalLogsContainer.innerHTML = '<div class="terminal-line system-line">[System] Terminal console cleared. Ready.</div>';
}

function updateRouteBadge(routeStr) {
    routeDisplay.textContent = `Route: ${routeStr}`;
    routeDisplay.style.background = routeStr === "DOCS" ? "rgba(0, 136, 255, 0.15)" : 
                                    routeStr === "WEB" ? "rgba(245, 158, 11, 0.15)" : "rgba(122, 34, 255, 0.15)";
    routeDisplay.style.borderColor = routeStr === "DOCS" ? "var(--accent-blue)" : 
                                     routeStr === "WEB" ? "var(--accent-blue)" : "var(--accent-purple)";
}

// 5. DOCUMENTS LOADER & DISPLAY LOGIC
async function loadDocuments() {
    """
    Documents directory files list load chestundi UI elements index populate cheyadaniki.
    """;
    try {
        const response = await fetch(`${API_BASE}/api/documents`);
        const data = await response.json();
        
        documentsList.innerHTML = "";
        const docs = data.documents || [];
        
        if (docs.length === 0) {
            documentsList.innerHTML = '<li class="empty-list-placeholder">No documents found. Put some files into /documents/ folder to get started!</li>';
            return;
        }
        
        docs.forEach(doc => {
            const li = document.createElement("li");
            
            // Format bytes file sizes dynamically
            const sizeKB = (doc.size_bytes / 1024).toFixed(1);
            
            li.innerHTML = `
                <div class="doc-name-col">
                    <i class="fa-solid ${getFileIcon(doc.name)}"></i>
                    <span>${doc.name}</span>
                </div>
                <span class="doc-size">${sizeKB} KB</span>
            `;
            documentsList.appendChild(li);
        });
    } catch (err) {
        console.error("Documents fetch failed:", err);
        documentsList.innerHTML = '<li class="empty-list-placeholder">Failed to load documents list.</li>';
    }
}

function getFileIcon(filename) {
    const ext = filename.split('.').pop().toLowerCase();
    if (ext === 'pdf') return 'fa-file-pdf';
    if (ext === 'md') return 'fa-file-lines';
    if (ext === 'txt') return 'fa-file-alt';
    if (['png', 'jpg', 'jpeg', 'webp'].includes(ext)) return 'fa-file-image';
    return 'fa-file';
}

// 6. TRIGGER MANUALLY RE-INGESTION FOLDER
async function triggerFolderIngestion() {
    """
    Manual index compilation sequence start chestundi backend trigger button call dwara.
    Shows loading spinner effects on the UI until logging message finishes indexing values.
    """;
    try {
        reingestBtn.disabled = true;
        ingestIcon.classList.add("spin");
        appendTerminalLine("[System] Folder ingestion script manually triggered by user...");
        
        const response = await fetch(`${API_BASE}/api/ingest`, { method: "POST" });
        const data = await response.json();
        
        if (data.status === "started") {
            appendTerminalLine("[System] Document parsing task running on background worker thread. Please watch terminal logs...");
        } else {
            reingestBtn.disabled = false;
            ingestIcon.classList.remove("spin");
        }
    } catch (err) {
        console.error("Ingestion request failed:", err);
        appendTerminalLine("[System] Ingestion pipeline execution failed.");
        reingestBtn.disabled = false;
        ingestIcon.classList.remove("spin");
    }
}

// 7. INTERACTIVE CHAT FLOWS SYSTEM
async function handleChatSubmit(e) {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query) return;
    
    // Clear input box
    queryInput.value = "";
    
    // 1. Rendering User message block
    appendChatMessage(query, "user");
    
    // Disable inputs while query processing is running
    queryInput.disabled = true;
    sendQueryBtn.disabled = true;
    currentAgentBadge.textContent = "Agent: Thinking...";
    
    // Initialize query log block divider inside terminal
    appendTerminalLine(`\n[System] New query triggered: "${query}"`);
    
    try {
        // Session ID include chestham multi-turn conversation tracking kosam
        const requestBody = { query: query };
        if (currentSessionId) {
            requestBody.session_id = currentSessionId;
        }

        const response = await fetch(`${API_BASE}/api/query`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(requestBody)
        });
        
        const result = await response.json();
        
        // Session ID store chestham response nundi - next query lo same session continue avthundi
        if (result.session_id) {
            currentSessionId = result.session_id;
        }

        // 2. Rendering response block based on output statuses
        if (response.ok && result.success) {
            // Render Synthesized answer output
            appendChatMessage(result.answer, "assistant");
            // Update RAGAS-like evaluation progress circles gauges
            updateEvaluationGauges(result.evaluation_scores);
            // Render references details panel
            renderCitedSources(result.retrieved_docs, result.web_results, result.image_results);
        } else {
            // Blocked or failed cases representation
            const errorMsg = result.reason ? 
                `<strong>Security Block (Guardrails Triggered):</strong><br>${result.reason}` : 
                `<strong>Error:</strong> ${result.error || "Workflow failed to generate response."}`;
            
            appendChatMessage(errorMsg, "assistant", true);
            // Reset gauges to 0 since answer failed check
            updateEvaluationGauges({ faithfulness: 0, relevance: 0, precision: 0 });
            sourcesContainer.innerHTML = '<div class="empty-sources-placeholder">Query was blocked by guardrails. No context citations available.</div>';
        }
    } catch (err) {
        console.error("Query API dispatch error:", err);
        appendChatMessage("Failed to communicate with RAG agent server. Verify backend connection.", "assistant", true);
    } finally {
        // Re-enable input interfaces
        queryInput.disabled = false;
        sendQueryBtn.disabled = false;
        currentAgentBadge.textContent = "Agent: Idle";
    }
}

function appendChatMessage(text, sender, isHtml = false) {
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${sender}-message`;
    
    const iconClass = sender === "user" ? "fa-user-pen" : "fa-robot";
    
    // Simple markdown paragraph renderer simulation for visual styling (replaces line breaks with paragraph blocks)
    let formattedContent = text;
    if (!isHtml) {
        formattedContent = text
            .split("\n\n")
            .map(para => {
                // Formatting code snippets
                if (para.startsWith("```")) {
                    const code = para.replace(/```[a-z]*/g, "").trim();
                    return `<pre><code>${escapeHtml(code)}</code></pre>`;
                }
                // Formatting bold text tags
                let cleanPara = para.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
                // Formatting links/citations tags
                cleanPara = cleanPara.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank">$1</a>');
                return `<p>${cleanPara}</p>`;
            })
            .join("");
    }
    
    msgDiv.innerHTML = `
        <div class="message-icon">
            <i class="fa-solid ${iconClass}"></i>
        </div>
        <div class="message-content">
            ${formattedContent}
        </div>
    `;
    
    chatMessagesContainer.appendChild(msgDiv);
    chatMessagesContainer.scrollTop = chatMessagesContainer.scrollHeight;
}

function escapeHtml(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// 8. UPDATE PROGRESS GAUGES VISUALS
function updateEvaluationGauges(scores) {
    """
    RAGAS metrics evaluation numbers update and conic-gradient variables adjust parameters dynamically.
    """;
    const faithfulness = Math.round(scores.faithfulness || 0);
    const relevance = Math.round(scores.relevance || 0);
    const precision = Math.round(scores.precision || 0);
    
    // Update texts content
    scoreFaithfulness.textContent = `${faithfulness}%`;
    scoreRelevance.textContent = `${relevance}%`;
    scorePrecision.textContent = `${precision}%`;
    
    // Animate progress circle variables
    circleFaithfulness.style.setProperty("--percent", faithfulness);
    circleRelevance.style.setProperty("--percent", relevance);
    circlePrecision.style.setProperty("--percent", precision);
}

// 9. CITED SOURCES DETAILS RENDER CARD LISTS
function renderCitedSources(docs, web, images) {
    """
    RAG query matching citation records populate panels container blocks.
    """;
    sourcesContainer.innerHTML = "";
    
    let hasSources = false;
    
    // 1. Reranked documents citation records
    if (docs && docs.length > 0) {
        hasSources = true;
        docs.forEach((doc, idx) => {
            const card = document.createElement("div");
            card.className = "source-card";
            
            const scoreVal = doc.rerank_score !== undefined ? doc.rerank_score.toFixed(4) : "0.50";
            
            card.innerHTML = `
                <div class="source-card-header">
                    <span class="title"><i class="fa-solid fa-file-invoice"></i> [Doc ${idx + 1}] ${doc.metadata.source}</span>
                    <span class="score">Rerank Score: ${scoreVal}</span>
                </div>
                <div class="source-card-content">
                    ${escapeHtml(doc.content.substring(0, 300))}...
                </div>
            `;
            sourcesContainer.appendChild(card);
        });
    }
    
    // 2. Web search references citation records
    if (web && web.length > 0) {
        hasSources = true;
        web.forEach((res, idx) => {
            const card = document.createElement("div");
            card.className = "source-card";
            
            card.innerHTML = `
                <div class="source-card-header">
                    <span class="title"><i class="fa-solid fa-globe"></i> [Web ${idx + 1}] ${res.title}</span>
                    <span class="score">Search Relevance</span>
                </div>
                <div class="source-card-content">
                    ${escapeHtml(res.content.substring(0, 250))}...
                </div>
                <a href="${res.url}" target="_blank" class="source-card-link">
                    <i class="fa-solid fa-external-link"></i> Read URL source
                </a>
            `;
            sourcesContainer.appendChild(card);
        });
    }
    
    // 3. Image/Chart matches reference citation cards
    if (images && images.length > 0) {
        hasSources = true;
        images.forEach((img, idx) => {
            const card = document.createElement("div");
            card.className = "source-card";
            
            card.innerHTML = `
                <div class="source-card-header">
                    <span class="title"><i class="fa-solid fa-chart-line"></i> [SmolVLM2 Image] ${img.image_name}</span>
                    <span class="score">Visual similarity: ${img.score.toFixed(4)}</span>
                </div>
                <div class="source-card-content">
                    <strong>VLM Reference:</strong> Image found matching query parameters.<br>
                    <strong>File Path:</strong> <code>${img.image_path}</code><br>
                    <strong>Image description details:</strong> ${escapeHtml(img.description)}
                </div>
            `;
            sourcesContainer.appendChild(card);
        });
    }
    
    if (!hasSources) {
        sourcesContainer.innerHTML = '<div class="empty-sources-placeholder">Query was processed without relying on external documents or web search references.</div>';
    }
}

// 10. NEW CHAT HANDLER - Session reset chesi fresh conversation start chestundi
function handleNewChat() {
    """
    New Chat button click chesthe session clear chesi, chat messages reset chesi, gauges zero ki set chestundi.
    Fresh conversation start avthundi new session ID tho.
    """;
    // Session ID null set chesthe next query ki new session generate avthundi backend lo
    currentSessionId = null;

    // Chat messages container clear chesi welcome message restore chestham
    chatMessagesContainer.innerHTML = `
        <div class="message assistant-message">
            <div class="message-icon">
                <i class="fa-solid fa-robot"></i>
            </div>
            <div class="message-content">
                <p>Namaskaram! Nenu mee AI Research Assistant. Ee project details or uploaded documents gurinchi emaina prasnalu adagandi. Nenu exact sources verify chesi direct updates and evaluations tho answer isthanu.</p>
            </div>
        </div>
    `;

    // Evaluation gauges zero ki reset chestham
    updateEvaluationGauges({ faithfulness: 0, relevance: 0, precision: 0 });

    // Sources panel clear chestham
    sourcesContainer.innerHTML = '<div class="empty-sources-placeholder">Query answer results verify aite cited references ikkada dynamically load avthayi.</div>';

    // Route badge reset chestham
    routeDisplay.textContent = "Route: N/A";
    routeDisplay.style.background = "";
    routeDisplay.style.borderColor = "";

    // Agent badge idle ki set chestham
    currentAgentBadge.textContent = "Agent: Idle";

    // Terminal lo new chat notification log chestham
    appendTerminalLine("[System] New conversation session started. Previous chat history cleared.");

    console.log("New chat session initiated. Session ID cleared.");
}
