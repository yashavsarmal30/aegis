//go:build !tinygo && !wasm

package mcp

import (
	"context"

	"github.com/aegis-ai/ai-security/core/schemas"
)

// MCPManagerInterface defines the interface for MCP management functionality.
// This interface allows different implementations (OSS and Enterprise) to be used
// interchangeably in the Aegis core.
type MCPManagerInterface interface {
	// Tool Operations
	// AddToolsToRequest parses available MCP tools and adds them to the request
	AddToolsToRequest(ctx context.Context, req *schemas.AegisRequest) *schemas.AegisRequest

	// GetAvailableTools returns all available MCP tools for the given context
	GetAvailableTools(ctx context.Context) []schemas.ChatTool

	// ExecuteToolCall executes a single tool call and returns the result
	ExecuteToolCall(ctx *schemas.AegisContext, request *schemas.AegisMCPRequest) (*schemas.AegisMCPResponse, error)

	// UpdateToolManagerConfig updates the configuration for the tool manager
	UpdateToolManagerConfig(config *schemas.MCPToolManagerConfig)

	// Agent Mode Operations
	// CheckAndExecuteAgentForChatRequest handles agent mode for Chat Completions API
	CheckAndExecuteAgentForChatRequest(
		ctx *schemas.AegisContext,
		req *schemas.AegisChatRequest,
		response *schemas.AegisChatResponse,
		makeReq func(ctx *schemas.AegisContext, req *schemas.AegisChatRequest) (*schemas.AegisChatResponse, *schemas.AegisError),
		executeTool func(ctx *schemas.AegisContext, request *schemas.AegisMCPRequest) (*schemas.AegisMCPResponse, error),
	) (*schemas.AegisChatResponse, *schemas.AegisError)

	// CheckAndExecuteAgentForResponsesRequest handles agent mode for Responses API
	CheckAndExecuteAgentForResponsesRequest(
		ctx *schemas.AegisContext,
		req *schemas.AegisResponsesRequest,
		response *schemas.AegisResponsesResponse,
		makeReq func(ctx *schemas.AegisContext, req *schemas.AegisResponsesRequest) (*schemas.AegisResponsesResponse, *schemas.AegisError),
		executeTool func(ctx *schemas.AegisContext, request *schemas.AegisMCPRequest) (*schemas.AegisMCPResponse, error),
	) (*schemas.AegisResponsesResponse, *schemas.AegisError)

	// Client Management
	// GetClients returns all MCP clients
	GetClients() []schemas.MCPClientState

	// AddClient adds a new MCP client with the given configuration
	AddClient(config *schemas.MCPClientConfig) error

	// RemoveClient removes an MCP client by ID
	RemoveClient(id string) error

	// UpdateClient updates an existing MCP client configuration
	UpdateClient(id string, updatedConfig *schemas.MCPClientConfig) error

	// ReconnectClient reconnects an MCP client by ID
	ReconnectClient(id string) error

	// Tool Registration
	// RegisterTool registers a local tool with the MCP server
	RegisterTool(name, description string, toolFunction MCPToolFunction[any], toolSchema schemas.ChatTool) error

	// Lifecycle
	// Cleanup performs cleanup of all MCP resources
	Cleanup() error
}

// Ensure MCPManager implements MCPManagerInterface
var _ MCPManagerInterface = (*MCPManager)(nil)
