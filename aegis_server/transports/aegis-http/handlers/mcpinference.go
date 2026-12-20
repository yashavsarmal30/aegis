package handlers

import (
	"fmt"
	"strings"

	"github.com/bytedance/sonic"
	aegis "github.com/aegis-ai/ai-security/core"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/aegis-ai/ai-security/transports/aegis-http/lib"
	"github.com/fasthttp/router"
	"github.com/valyala/fasthttp"
)

type MCPInferenceHandler struct {
	client *aegis.Aegis
	store  *lib.Config
}

// NewMCPInferenceHandler creates a new MCP inference handler instance.
func NewMCPInferenceHandler(client *aegis.Aegis, store *lib.Config) *MCPInferenceHandler {
	return &MCPInferenceHandler{
		client: client,
		store:  store,
	}
}

// RegisterRoutes registers the MCP inference routes
func (h *MCPInferenceHandler) RegisterRoutes(r *router.Router, middlewares ...schemas.AegisHTTPMiddleware) {
	r.POST("/v1/mcp/tool/execute", lib.ChainMiddlewares(h.executeTool, middlewares...))
}

// executeTool handles POST /v1/mcp/tool/execute - Execute MCP tool
func (h *MCPInferenceHandler) executeTool(ctx *fasthttp.RequestCtx) {
	// Check format query parameter
	format := strings.ToLower(string(ctx.QueryArgs().Peek("format")))
	switch format {
	case "chat", "":
		h.executeChatMCPTool(ctx)
	case "responses":
		h.executeResponsesMCPTool(ctx)
	default:
		SendError(ctx, fasthttp.StatusBadRequest, "Invalid format value, must be 'chat' or 'responses'")
		return
	}
}

// executeChatMCPTool handles POST /v1/mcp/tool/execute?format=chat - Execute MCP tool
func (h *MCPInferenceHandler) executeChatMCPTool(ctx *fasthttp.RequestCtx) {
	var req schemas.ChatAssistantMessageToolCall
	if err := sonic.Unmarshal(ctx.PostBody(), &req); err != nil {
		SendError(ctx, fasthttp.StatusBadRequest, fmt.Sprintf("Invalid request format: %v", err))
		return
	}

	// Validate required fields
	if req.Function.Name == nil || *req.Function.Name == "" {
		SendError(ctx, fasthttp.StatusBadRequest, "Tool function name is required")
		return
	}

	// Convert context
	aegisCtx, cancel := lib.ConvertToAegisContext(ctx, false, h.store.GetHeaderMatcher())
	defer cancel() // Ensure cleanup on function exit
	if aegisCtx == nil {
		SendError(ctx, fasthttp.StatusBadRequest, "Failed to convert context")
		return
	}
	result, aegisErr := h.client.ExecuteChatMCPTool(aegisCtx, &req)
	if aegisErr != nil {
		SendAegisError(ctx, aegisErr)
		return
	}
	SendJSON(ctx, result)
}

// executeResponsesMCPTool handles POST /v1/mcp/tool/execute?format=responses - Execute MCP tool
func (h *MCPInferenceHandler) executeResponsesMCPTool(ctx *fasthttp.RequestCtx) {
	var req schemas.ResponsesToolMessage
	if err := sonic.Unmarshal(ctx.PostBody(), &req); err != nil {
		SendError(ctx, fasthttp.StatusBadRequest, fmt.Sprintf("Invalid request format: %v", err))
		return
	}

	// Validate required fields
	if req.Name == nil || *req.Name == "" {
		SendError(ctx, fasthttp.StatusBadRequest, "Tool function name is required")
		return
	}

	// Convert context
	aegisCtx, cancel := lib.ConvertToAegisContext(ctx, false, h.store.GetHeaderMatcher())
	defer cancel() // Ensure cleanup on function exit
	if aegisCtx == nil {
		SendError(ctx, fasthttp.StatusBadRequest, "Failed to convert context")
		return
	}
	result, aegisErr := h.client.ExecuteResponsesMCPTool(aegisCtx, &req)
	if aegisErr != nil {
		SendAegisError(ctx, aegisErr)
		return
	}
	SendJSON(ctx, result)
}
