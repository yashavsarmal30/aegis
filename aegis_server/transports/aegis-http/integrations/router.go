// Package integrations provides a generic router framework for handling different LLM provider APIs.
//
// CENTRALIZED STREAMING ARCHITECTURE:
//
// This package implements a centralized streaming approach where all stream handling logic
// is consolidated in the GenericRouter, eliminating the need for provider-specific StreamHandler
// implementations. The key components are:
//
// 1. StreamConfig: Defines streaming configuration for each route, including:
//   - ResponseConverter: Converts AegisResponse to provider-specific streaming format
//   - ErrorConverter: Converts AegisError to provider-specific streaming error format
//
// 2. Centralized Stream Processing: The GenericRouter handles all streaming logic:
//   - SSE header management
//   - Stream channel processing
//   - Error handling and conversion
//   - Response formatting and flushing
//   - Stream closure (handled automatically by provider implementation)
//
// 3. Provider-Specific Type Conversion: Integration types.go files only handle type conversion:
//   - Derive{Provider}StreamFromAegisResponse: Convert responses to streaming format
//   - Derive{Provider}StreamFromAegisError: Convert errors to streaming error format
//
// BENEFITS:
// - Eliminates code duplication across provider-specific stream handlers
// - Centralizes streaming logic for consistency and maintainability
// - Separates concerns: routing logic vs type conversion
// - Automatic stream closure management by provider implementations
// - Consistent error handling across all providers
//
// USAGE EXAMPLE:
//
//	routes := []RouteConfig{
//	  {
//	    Path: "/openai/chat/completions",
//	    Method: "POST",
//	    // ... other configs ...
//	    StreamConfig: &StreamConfig{
//	      ResponseConverter: func(resp *schemas.AegisResponse) (interface{}, error) {
//	        return DeriveOpenAIStreamFromAegisResponse(resp), nil
//	      },
//	      ErrorConverter: func(err *schemas.AegisError) interface{} {
//	        return DeriveOpenAIStreamFromAegisError(err)
//	      },
//	    },
//	  },
//	}
package integrations

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"strconv"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws/protocol/eventstream"
	"github.com/bytedance/sonic"
	aegis "github.com/aegis-ai/ai-security/core"
	"github.com/aegis-ai/ai-security/core/providers/bedrock"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/aegis-ai/ai-security/framework/logstore"
	"github.com/aegis-ai/ai-security/transports/aegis-http/lib"
	"github.com/fasthttp/router"
	"github.com/valyala/fasthttp"
)

// ExtensionRouter defines the interface that all integration routers must implement
// to register their routes with the main HTTP router.
type ExtensionRouter interface {
	RegisterRoutes(r *router.Router, middlewares ...schemas.AegisHTTPMiddleware)
}

// StreamingRequest interface for requests that support streaming
type StreamingRequest interface {
	IsStreamingRequested() bool
}

// RequestWithSettableExtraParams is implemented by request types that accept
// provider-specific extra parameters via the extra_params JSON key. The
// integration router extracts extra_params from the raw request body and
// passes them through so they propagate to the downstream provider.
type RequestWithSettableExtraParams interface {
	SetExtraParams(params map[string]interface{})
}

// BatchRequest wraps a Aegis batch request with its type information.
type BatchRequest struct {
	Type            schemas.RequestType
	CreateRequest   *schemas.AegisBatchCreateRequest
	ListRequest     *schemas.AegisBatchListRequest
	RetrieveRequest *schemas.AegisBatchRetrieveRequest
	CancelRequest   *schemas.AegisBatchCancelRequest
	DeleteRequest   *schemas.AegisBatchDeleteRequest
	ResultsRequest  *schemas.AegisBatchResultsRequest
}

// FileRequest wraps a Aegis file request with its type information.
type FileRequest struct {
	Type            schemas.RequestType
	UploadRequest   *schemas.AegisFileUploadRequest
	ListRequest     *schemas.AegisFileListRequest
	RetrieveRequest *schemas.AegisFileRetrieveRequest
	DeleteRequest   *schemas.AegisFileDeleteRequest
	ContentRequest  *schemas.AegisFileContentRequest
}

// ContainerRequest wraps a Aegis container request with its type information.
type ContainerRequest struct {
	Type            schemas.RequestType
	CreateRequest   *schemas.AegisContainerCreateRequest
	ListRequest     *schemas.AegisContainerListRequest
	RetrieveRequest *schemas.AegisContainerRetrieveRequest
	DeleteRequest   *schemas.AegisContainerDeleteRequest
}

// ContainerFileRequest is a wrapper for Aegis container file requests.
type ContainerFileRequest struct {
	Type            schemas.RequestType
	CreateRequest   *schemas.AegisContainerFileCreateRequest
	ListRequest     *schemas.AegisContainerFileListRequest
	RetrieveRequest *schemas.AegisContainerFileRetrieveRequest
	ContentRequest  *schemas.AegisContainerFileContentRequest
	DeleteRequest   *schemas.AegisContainerFileDeleteRequest
}

// BatchRequestConverter is a function that converts integration-specific batch requests to Aegis format.
type BatchRequestConverter func(ctx *schemas.AegisContext, req interface{}) (*BatchRequest, error)

// FileRequestConverter is a function that converts integration-specific file requests to Aegis format.
type FileRequestConverter func(ctx *schemas.AegisContext, req interface{}) (*FileRequest, error)

// ContainerRequestConverter is a function that converts integration-specific container requests to Aegis format.
type ContainerRequestConverter func(ctx *schemas.AegisContext, req interface{}) (*ContainerRequest, error)

// ContainerFileRequestConverter is a function that converts integration-specific container file requests to Aegis format.
type ContainerFileRequestConverter func(ctx *schemas.AegisContext, req interface{}) (*ContainerFileRequest, error)

// RequestConverter is a function that converts integration-specific requests to Aegis format.
// It takes the parsed request object and returns a AegisRequest ready for processing.
type RequestConverter func(ctx *schemas.AegisContext, req interface{}) (*schemas.AegisRequest, error)

// ListModelsResponseConverter is a function that converts AegisListModelsResponse to integration-specific format.
// It takes a AegisListModelsResponse and returns the format expected by the specific integration.
type ListModelsResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisListModelsResponse) (interface{}, error)

// TextResponseConverter is a function that converts AegisTextCompletionResponse to integration-specific format.
// It takes a AegisTextCompletionResponse and returns the format expected by the specific integration.
type TextResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisTextCompletionResponse) (interface{}, error)

// ChatResponseConverter is a function that converts AegisChatResponse to integration-specific format.
// It takes a AegisChatResponse and returns the format expected by the specific integration.
type ChatResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisChatResponse) (interface{}, error)

// AsyncChatResponseConverter is a function that converts an async job response to an integration-specific format.
// It takes an async job response and a method to convert the chat response, and returns the integration-specific format, extra headers, and an error.
type AsyncChatResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AsyncJobResponse, chatResponseConverter ChatResponseConverter) (interface{}, map[string]string, error)

// ResponsesResponseConverter is a function that converts AegisResponsesResponse to integration-specific format.
// It takes a AegisResponsesResponse and returns the format expected by the specific integration.
type ResponsesResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisResponsesResponse) (interface{}, error)

// AsyncResponsesResponseConverter is a function that converts an async job response to an integration-specific format.
// It takes an async job response and a method to convert the responses response, and returns the integration-specific format, extra headers, and an error.
type AsyncResponsesResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AsyncJobResponse, responsesResponseConverter ResponsesResponseConverter) (interface{}, map[string]string, error)

// EmbeddingResponseConverter is a function that converts AegisEmbeddingResponse to integration-specific format.
// It takes a AegisEmbeddingResponse and returns the format expected by the specific integration.
type EmbeddingResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisEmbeddingResponse) (interface{}, error)

// RerankResponseConverter is a function that converts AegisRerankResponse to integration-specific format.
// It takes a AegisRerankResponse and returns the format expected by the specific integration.
type RerankResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisRerankResponse) (interface{}, error)

// SpeechResponseConverter is a function that converts AegisSpeechResponse to integration-specific format.
// It takes a AegisSpeechResponse and returns the format expected by the specific integration.
type SpeechResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisSpeechResponse) (interface{}, error)

// TranscriptionResponseConverter is a function that converts AegisTranscriptionResponse to integration-specific format.
// It takes a AegisTranscriptionResponse and returns the format expected by the specific integration.
type TranscriptionResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisTranscriptionResponse) (interface{}, error)

// BatchCreateResponseConverter is a function that converts AegisBatchCreateResponse to integration-specific format.
// It takes a AegisBatchCreateResponse and returns the format expected by the specific integration.
type BatchCreateResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchCreateResponse) (interface{}, error)

// BatchListResponseConverter is a function that converts AegisBatchListResponse to integration-specific format.
// It takes a AegisBatchListResponse and returns the format expected by the specific integration.
type BatchListResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchListResponse) (interface{}, error)

// BatchRetrieveResponseConverter is a function that converts AegisBatchRetrieveResponse to integration-specific format.
// It takes a AegisBatchRetrieveResponse and returns the format expected by the specific integration.
type BatchRetrieveResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchRetrieveResponse) (interface{}, error)

// BatchCancelResponseConverter is a function that converts AegisBatchCancelResponse to integration-specific format.
// It takes a AegisBatchCancelResponse and returns the format expected by the specific integration.
type BatchCancelResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchCancelResponse) (interface{}, error)

// BatchResultsResponseConverter is a function that converts AegisBatchResultsResponse to integration-specific format.
// It takes a AegisBatchResultsResponse and returns the format expected by the specific integration.
type BatchResultsResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchResultsResponse) (interface{}, error)

// BatchDeleteResponseConverter is a function that converts AegisBatchDeleteResponse to integration-specific format.
// It takes a AegisBatchDeleteResponse and returns the format expected by the specific integration.
type BatchDeleteResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisBatchDeleteResponse) (interface{}, error)

// FileUploadResponseConverter is a function that converts AegisFileUploadResponse to integration-specific format.
// It takes a AegisFileUploadResponse and returns the format expected by the specific integration.
type FileUploadResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisFileUploadResponse) (interface{}, error)

// FileListResponseConverter is a function that converts AegisFileListResponse to integration-specific format.
// It takes a AegisFileListResponse and returns the format expected by the specific integration.
type FileListResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisFileListResponse) (interface{}, error)

// FileRetrieveResponseConverter is a function that converts AegisFileRetrieveResponse to integration-specific format.
// It takes a AegisFileRetrieveResponse and returns the format expected by the specific integration.
type FileRetrieveResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisFileRetrieveResponse) (interface{}, error)

// FileDeleteResponseConverter is a function that converts AegisFileDeleteResponse to integration-specific format.
// It takes a AegisFileDeleteResponse and returns the format expected by the specific integration.
type FileDeleteResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisFileDeleteResponse) (interface{}, error)

// FileContentResponseConverter is a function that converts AegisFileContentResponse to integration-specific format.
// It takes a AegisFileContentResponse and returns the format expected by the specific integration.
// Note: This may return binary data or a wrapper object depending on the integration.
type FileContentResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisFileContentResponse) (interface{}, error)

// ContainerCreateResponseConverter is a function that converts AegisContainerCreateResponse to integration-specific format.
// It takes a AegisContainerCreateResponse and returns the format expected by the specific integration.
type ContainerCreateResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerCreateResponse) (interface{}, error)

// ContainerListResponseConverter is a function that converts AegisContainerListResponse to integration-specific format.
// It takes a AegisContainerListResponse and returns the format expected by the specific integration.
type ContainerListResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerListResponse) (interface{}, error)

// ContainerRetrieveResponseConverter is a function that converts AegisContainerRetrieveResponse to integration-specific format.
// It takes a AegisContainerRetrieveResponse and returns the format expected by the specific integration.
type ContainerRetrieveResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerRetrieveResponse) (interface{}, error)

// ContainerDeleteResponseConverter is a function that converts AegisContainerDeleteResponse to integration-specific format.
// It takes a AegisContainerDeleteResponse and returns the format expected by the specific integration.
type ContainerDeleteResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerDeleteResponse) (interface{}, error)

// ContainerFileCreateResponseConverter is a function that converts AegisContainerFileCreateResponse to integration-specific format.
// It takes a AegisContainerFileCreateResponse and returns the format expected by the specific integration.
type ContainerFileCreateResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerFileCreateResponse) (interface{}, error)

// ContainerFileListResponseConverter is a function that converts AegisContainerFileListResponse to integration-specific format.
// It takes a AegisContainerFileListResponse and returns the format expected by the specific integration.
type ContainerFileListResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerFileListResponse) (interface{}, error)

// ContainerFileRetrieveResponseConverter is a function that converts AegisContainerFileRetrieveResponse to integration-specific format.
// It takes a AegisContainerFileRetrieveResponse and returns the format expected by the specific integration.
type ContainerFileRetrieveResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerFileRetrieveResponse) (interface{}, error)

// ContainerFileContentResponseConverter is a function that converts AegisContainerFileContentResponse to integration-specific format.
// It takes a AegisContainerFileContentResponse and returns the format expected by the specific integration.
type ContainerFileContentResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerFileContentResponse) (interface{}, error)

// ContainerFileDeleteResponseConverter is a function that converts AegisContainerFileDeleteResponse to integration-specific format.
// It takes a AegisContainerFileDeleteResponse and returns the format expected by the specific integration.
type ContainerFileDeleteResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisContainerFileDeleteResponse) (interface{}, error)

// CountTokensResponseConverter is a function that converts AegisCountTokensResponse to integration-specific format.
// It takes a AegisCountTokensResponse and returns the format expected by the specific integration.
type CountTokensResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisCountTokensResponse) (interface{}, error)

// TextStreamResponseConverter is a function that converts AegisTextCompletionResponse to integration-specific streaming format.
// It takes a AegisTextCompletionResponse and returns the event type and the streaming format expected by the specific integration.
type TextStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisTextCompletionResponse) (string, interface{}, error)

// ChatStreamResponseConverter is a function that converts AegisChatResponse to integration-specific streaming format.
// It takes a AegisChatResponse and returns the event type and the streaming format expected by the specific integration.
type ChatStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisChatResponse) (string, interface{}, error)

// ResponsesStreamResponseConverter is a function that converts AegisResponsesStreamResponse to integration-specific streaming format.
// It takes a AegisResponsesStreamResponse and returns a single event type and payload, which can itself encode one or more SSE events if needed by the integration.
type ResponsesStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisResponsesStreamResponse) (string, interface{}, error)

// SpeechStreamResponseConverter is a function that converts AegisSpeechStreamResponse to integration-specific streaming format.
// It takes a AegisSpeechStreamResponse and returns the event type and the streaming format expected by the specific integration.
type SpeechStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisSpeechStreamResponse) (string, interface{}, error)

// TranscriptionStreamResponseConverter is a function that converts AegisTranscriptionStreamResponse to integration-specific streaming format.
// It takes a AegisTranscriptionStreamResponse and returns the event type and the streaming format expected by the specific integration.
type TranscriptionStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisTranscriptionStreamResponse) (string, interface{}, error)

// ImageGenerationResponseConverter is a function that converts AegisImageGenerationResponse to integration-specific format.
// It takes a AegisImageGenerationResponse and returns the format expected by the specific integration.
type ImageGenerationResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisImageGenerationResponse) (interface{}, error)

// ImageGenerationStreamResponseConverter is a function that converts AegisImageGenerationStreamResponse to integration-specific streaming format.
// It takes a AegisImageGenerationStreamResponse and returns the event type and the streaming format expected by the specific integration.
type ImageGenerationStreamResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisImageGenerationStreamResponse) (string, interface{}, error)

// ImageEditResponseConverter is a function that converts AegisImageGenerationResponse to integration-specific format.
// It takes a AegisImageGenerationResponse and returns the format expected by the specific integration.
type ImageEditResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisImageGenerationResponse) (interface{}, error)

// VideoGenerationResponseConverter is a function that converts AegisVideoGenerationResponse to integration-specific format.
// It takes a AegisVideoGenerationResponse and returns the format expected by the specific integration.
type VideoGenerationResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisVideoGenerationResponse) (interface{}, error)

// VideoDownloadResponseConverter is a function that converts AegisVideoDownloadResponse to integration-specific format.
// It takes a AegisVideoDownloadResponse and returns the format expected by the specific integration.
type VideoDownloadResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisVideoDownloadResponse) (interface{}, error)

// VideoRetrieveAsDownloadConverter is a function that converts AegisVideoGenerationResponse to integration-specific format.
// It takes a AegisVideoGenerationResponse and returns the format expected by the specific integration.
type VideoRetrieveAsDownloadConverter func(ctx *schemas.AegisContext, resp *schemas.AegisVideoGenerationResponse) (interface{}, error)

// VideoDeleteResponseConverter is a function that converts AegisVideoDeleteResponse to integration-specific format.
// It takes a AegisVideoDeleteResponse and returns the format expected by the specific integration.
type VideoDeleteResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisVideoDeleteResponse) (interface{}, error)

// VideoListResponseConverter is a function that converts AegisVideoListResponse to integration-specific format.
// It takes a AegisVideoListResponse and returns the format expected by the specific integration.
type VideoListResponseConverter func(ctx *schemas.AegisContext, resp *schemas.AegisVideoListResponse) (interface{}, error)

// ErrorConverter is a function that converts AegisError to integration-specific format.
// It takes a AegisError and returns the format expected by the specific integration.
type ErrorConverter func(ctx *schemas.AegisContext, err *schemas.AegisError) interface{}

// StreamErrorConverter is a function that converts AegisError to integration-specific streaming error format.
// It takes a AegisError and returns the streaming error format expected by the specific integration.
type StreamErrorConverter func(ctx *schemas.AegisContext, err *schemas.AegisError) interface{}

// RequestParser is a function that handles custom request body parsing.
// It replaces the default JSON parsing when configured (e.g., for multipart/form-data).
// The parser should populate the provided request object from the fasthttp context.
// If it returns an error, the request processing stops.
type RequestParser func(ctx *fasthttp.RequestCtx, req interface{}) error

// PreRequestCallback is called after parsing the request but before processing through Aegis.
// It can be used to modify the request object (e.g., extract model from URL parameters)
// or perform validation. If it returns an error, the request processing stops.
// It can also modify the aegis context based on the request context before it is given to Aegis.
type PreRequestCallback func(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, req interface{}) error

// PostRequestCallback is called after processing the request but before sending the response.
// It can be used to modify the response or perform additional logging/metrics.
// If it returns an error, an error response is sent instead of the success response.
type PostRequestCallback func(ctx *fasthttp.RequestCtx, req interface{}, resp interface{}) error

// HTTPRequestTypeGetter is a function type that accepts only a *fasthttp.RequestCtx and
// returns a schemas.RequestType indicating the HTTP request type derived from the context.
type HTTPRequestTypeGetter func(ctx *fasthttp.RequestCtx) schemas.RequestType

// ShortCircuit is a function that determines if the request should be short-circuited.
type ShortCircuit func(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, req interface{}) (bool, error)

// StreamConfig defines streaming-specific configuration for an integration
//
// SSE FORMAT BEHAVIOR:
//
// The ResponseConverter and ErrorConverter functions in StreamConfig can return either:
//
// 1. OBJECTS (interface{} that's not a string):
//   - Will be JSON marshaled and sent as standard SSE: data: {json}\n\n
//   - Use this for most providers (OpenAI, Google, etc.)
//   - Example: return map[string]interface{}{"delta": {"content": "hello"}}
//   - Result: data: {"delta":{"content":"hello"}}\n\n
//
// 2. STRINGS:
//   - Will be sent directly as-is without any modification
//   - Use this for providers requiring custom SSE event types (Anthropic, etc.)
//   - Example: return "event: content_block_delta\ndata: {\"type\":\"text\"}\n\n"
//   - Result: event: content_block_delta
//     data: {"type":"text"}
//
// Choose the appropriate return type based on your provider's SSE specification.
type StreamConfig struct {
	TextStreamResponseConverter            TextStreamResponseConverter            // Function to convert AegisTextCompletionResponse to streaming format
	ChatStreamResponseConverter            ChatStreamResponseConverter            // Function to convert AegisChatResponse to streaming format
	ResponsesStreamResponseConverter       ResponsesStreamResponseConverter       // Function to convert AegisResponsesResponse to streaming format
	SpeechStreamResponseConverter          SpeechStreamResponseConverter          // Function to convert AegisSpeechResponse to streaming format
	TranscriptionStreamResponseConverter   TranscriptionStreamResponseConverter   // Function to convert AegisTranscriptionResponse to streaming format
	ImageGenerationStreamResponseConverter ImageGenerationStreamResponseConverter // Function to convert AegisImageGenerationStreamResponse to streaming format
	ErrorConverter                         StreamErrorConverter                   // Function to convert AegisError to streaming error format
}

type RouteConfigType string

const (
	RouteConfigTypeOpenAI    RouteConfigType = "openai"
	RouteConfigTypeAnthropic RouteConfigType = "anthropic"
	RouteConfigTypeGenAI     RouteConfigType = "genai"
	RouteConfigTypeBedrock   RouteConfigType = "bedrock"
	RouteConfigTypeCohere    RouteConfigType = "cohere"
)

// RouteConfig defines the configuration for a single route in an integration.
// It specifies the path, method, and handlers for request/response conversion.
type RouteConfig struct {
	Type                                   RouteConfigType                        // Type of the route
	Path                                   string                                 // HTTP path pattern (e.g., "/openai/v1/chat/completions")
	Method                                 string                                 // HTTP method (POST, GET, PUT, DELETE)
	GetHTTPRequestType                     HTTPRequestTypeGetter                  // Function to get the HTTP request type from the context (SHOULD NOT BE NIL)
	GetRequestTypeInstance                 func(ctx context.Context) interface{}  // Factory function to create request instance (SHOULD NOT BE NIL)
	RequestParser                          RequestParser                          // Optional: custom request parsing (e.g., multipart/form-data)
	RequestConverter                       RequestConverter                       // Function to convert request to AegisRequest (for inference requests)
	BatchRequestConverter                  BatchRequestConverter                  // Function to convert request to BatchRequest (for batch operations)
	FileRequestConverter                   FileRequestConverter                   // Function to convert request to FileRequest (for file operations)
	ContainerRequestConverter              ContainerRequestConverter              // Function to convert request to ContainerRequest (for container operations)
	ContainerFileRequestConverter          ContainerFileRequestConverter          // Function to convert request to ContainerFileRequest (for container file operations)
	ListModelsResponseConverter            ListModelsResponseConverter            // Function to convert AegisListModelsResponse to integration format (SHOULD NOT BE NIL)
	TextResponseConverter                  TextResponseConverter                  // Function to convert AegisTextCompletionResponse to integration format (SHOULD NOT BE NIL)
	ChatResponseConverter                  ChatResponseConverter                  // Function to convert AegisChatResponse to integration format (SHOULD NOT BE NIL)
	AsyncChatResponseConverter             AsyncChatResponseConverter             // Function to convert AsyncJobResponse to integration format (SHOULD NOT BE NIL)
	ResponsesResponseConverter             ResponsesResponseConverter             // Function to convert AegisResponsesResponse to integration format (SHOULD NOT BE NIL)
	AsyncResponsesResponseConverter        AsyncResponsesResponseConverter        // Function to convert AsyncJobResponse to integration format (SHOULD NOT BE NIL)
	EmbeddingResponseConverter             EmbeddingResponseConverter             // Function to convert AegisEmbeddingResponse to integration format (SHOULD NOT BE NIL)
	RerankResponseConverter                RerankResponseConverter                // Function to convert AegisRerankResponse to integration format
	SpeechResponseConverter                SpeechResponseConverter                // Function to convert AegisSpeechResponse to integration format (SHOULD NOT BE NIL)
	TranscriptionResponseConverter         TranscriptionResponseConverter         // Function to convert AegisTranscriptionResponse to integration format (SHOULD NOT BE NIL)
	ImageGenerationResponseConverter       ImageGenerationResponseConverter       // Function to convert AegisImageGenerationResponse to integration format (SHOULD NOT BE NIL)
	VideoGenerationResponseConverter       VideoGenerationResponseConverter       // Function to convert AegisVideoGenerationResponse to integration format (SHOULD NOT BE NIL)
	VideoDownloadResponseConverter         VideoDownloadResponseConverter         // Function to convert AegisVideoDownloadResponse to integration format (SHOULD NOT BE NIL)
	VideoDeleteResponseConverter           VideoDeleteResponseConverter           // Function to convert AegisVideoDeleteResponse to integration format (SHOULD NOT BE NIL)
	VideoListResponseConverter             VideoListResponseConverter             // Function to convert AegisVideoListResponse to integration format (SHOULD NOT BE NIL)
	BatchCreateResponseConverter           BatchCreateResponseConverter           // Function to convert AegisBatchCreateResponse to integration format
	BatchListResponseConverter             BatchListResponseConverter             // Function to convert AegisBatchListResponse to integration format
	BatchRetrieveResponseConverter         BatchRetrieveResponseConverter         // Function to convert AegisBatchRetrieveResponse to integration format
	BatchCancelResponseConverter           BatchCancelResponseConverter           // Function to convert AegisBatchCancelResponse to integration format
	BatchDeleteResponseConverter           BatchDeleteResponseConverter           // Function to convert AegisBatchDeleteResponse to integration format
	BatchResultsResponseConverter          BatchResultsResponseConverter          // Function to convert AegisBatchResultsResponse to integration format
	FileUploadResponseConverter            FileUploadResponseConverter            // Function to convert AegisFileUploadResponse to integration format
	FileListResponseConverter              FileListResponseConverter              // Function to convert AegisFileListResponse to integration format
	FileRetrieveResponseConverter          FileRetrieveResponseConverter          // Function to convert AegisFileRetrieveResponse to integration format
	FileDeleteResponseConverter            FileDeleteResponseConverter            // Function to convert AegisFileDeleteResponse to integration format
	FileContentResponseConverter           FileContentResponseConverter           // Function to convert AegisFileContentResponse to integration format
	ContainerCreateResponseConverter       ContainerCreateResponseConverter       // Function to convert AegisContainerCreateResponse to integration format
	ContainerListResponseConverter         ContainerListResponseConverter         // Function to convert AegisContainerListResponse to integration format
	ContainerRetrieveResponseConverter     ContainerRetrieveResponseConverter     // Function to convert AegisContainerRetrieveResponse to integration format
	ContainerDeleteResponseConverter       ContainerDeleteResponseConverter       // Function to convert AegisContainerDeleteResponse to integration format
	ContainerFileCreateResponseConverter   ContainerFileCreateResponseConverter   // Function to convert AegisContainerFileCreateResponse to integration format
	ContainerFileListResponseConverter     ContainerFileListResponseConverter     // Function to convert AegisContainerFileListResponse to integration format
	ContainerFileRetrieveResponseConverter ContainerFileRetrieveResponseConverter // Function to convert AegisContainerFileRetrieveResponse to integration format
	ContainerFileContentResponseConverter  ContainerFileContentResponseConverter  // Function to convert AegisContainerFileContentResponse to integration format
	ContainerFileDeleteResponseConverter   ContainerFileDeleteResponseConverter   // Function to convert AegisContainerFileDeleteResponse to integration format
	CountTokensResponseConverter           CountTokensResponseConverter           // Function to convert AegisCountTokensResponse to integration format
	ErrorConverter                         ErrorConverter                         // Function to convert AegisError to integration format (SHOULD NOT BE NIL)
	StreamConfig                           *StreamConfig                          // Optional: Streaming configuration (if nil, streaming not supported)
	PreCallback                            PreRequestCallback                     // Optional: called after parsing but before Aegis processing
	PostCallback                           PostRequestCallback                    // Optional: called after request processing
	ShortCircuit                           ShortCircuit
}

type PassthroughConfig struct {
	Provider         schemas.ModelProvider                                              // which provider's key pool to draw from
	ProviderDetector func(ctx *fasthttp.RequestCtx, model string) schemas.ModelProvider // optional: dynamic provider detection
	StripPrefix      []string                                                           // e.g. "/openai" - stripped before forwarding
}

// LargePayloadHook is called before body parsing to detect and set up large payload streaming.
// If it returns skipBodyParse=true, the router skips JSON parsing of the request body.
// The hook is responsible for setting all relevant context keys (AegisContextKeyLargePayloadMode,
// AegisContextKeyLargePayloadReader, AegisContextKeyLargePayloadContentLength,
// AegisContextKeyLargePayloadMetadata) when activating large payload mode.
type LargePayloadHook func(
	ctx *fasthttp.RequestCtx,
	aegisCtx *schemas.AegisContext,
	routeType RouteConfigType,
) (skipBodyParse bool, err error)

// LargeResponseHook is called before streaming a large response body to the client.
// Enterprise uses this to wrap the response reader with Phase B scanning (e.g., usage extraction
// from the full response stream when usage is beyond the Phase A prefetch window).
// The hook receives the aegis context with AegisContextKeyLargeResponseReader already set
// and may replace the reader on context with a wrapped version.
type LargeResponseHook func(
	ctx *fasthttp.RequestCtx,
	aegisCtx *schemas.AegisContext,
)

// GenericRouter provides a reusable router implementation for all integrations.
// It handles the common flow of: parse request → convert to Aegis → execute → convert response.
// Integration-specific logic is handled through the RouteConfig callbacks and converters.
type GenericRouter struct {
	client            *aegis.Aegis // Aegis client for executing requests
	handlerStore      lib.HandlerStore             // Config provider for the router
	routes            []RouteConfig                // List of route configurations
	passthroughCfg    *PassthroughConfig
	logger            schemas.Logger    // Logger for the router
	largePayloadHook  LargePayloadHook  // Optional: enterprise hook for large payload detection
	largeResponseHook LargeResponseHook // Optional: enterprise hook for large response scanning
	// agenticCacheHook bridges semantic-cache hit/miss signals from this
	// integration path (openai/v1/chat/completions, /genai/..., /anthropic/...)
	// into the agentic-cache analytics. Without it, the dashboard's cache
	// counters only see traffic through the direct /v1/chat/completions
	// route used by older clients - the OpenAI-compat / Anthropic-compat /
	// Gemini-compat surfaces silently bypass the bridge and the Agentic
	// Cache tab stays at zero.
	agenticCacheHook AgenticCacheBridgeHook

	// agenticUsageHook attributes an LLM call's tokens / cost to the calling
	// agent's observability trace (Cost & Tokens / Top Models / Tokens-per-$
	// panels). Unlike the cache hook it needs the unified response shape, so
	// it is invoked from handleNonStreamingRequest where the
	// *schemas.AegisResponse still exists - before conversion to the
	// provider-specific (OpenAI / Gemini / Anthropic) wire format. Without it,
	// agent traffic on the compat surfaces never feeds agentic_traces.cost_usd
	// and those panels stay empty. Fail-open; the underlying sink is async.
	agenticUsageHook AgenticLLMUsageHook
}

// AgenticCacheBridgeHook is invoked after every successful, non-streaming
// response on the GenericRouter path. Implementations should attribute the
// observed semantic-cache outcome (hit/miss) to the agentic cache's per-
// (tenant, workspace, vk) counters. Fail-open - the hook must never block
// or panic the response.
//
// The hit/miss signal is read from the unified response's CacheDebug
// (the semanticcache plugin attaches it on every attempted lookup), so
// the hook receives the response the same way AgenticLLMUsageHook does.
// Token + cost extraction would require the native response shape
// (OpenAI / Gemini / Anthropic differ), so the hook intentionally
// records the OUTCOME (hit/miss) without token-level $/savings detail.
// The dashboards still get a working hit rate; the direct
// /v1/chat/completions route records the full breakdown via the
// original recordLLMCacheOutcome path.
type AgenticCacheBridgeHook func(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, resp *schemas.AegisResponse)

// SetAgenticCacheBridgeHook wires the bridge. Server bootstrap calls this
// after the agentic runtime is constructed so the OpenAI-compat surface
// emits cache events the same way the direct route does.
func (g *GenericRouter) SetAgenticCacheBridgeHook(hook AgenticCacheBridgeHook) {
	g.agenticCacheHook = hook
}

// AgenticLLMUsageHook is invoked after every successful, non-streaming chat /
// text / responses call on the GenericRouter path, with the unified
// AegisResponse so the implementation can read token usage uniformly
// across provider shapes. Implementations attribute the tokens / cost to the
// agent's observability trace (gated to agent VKs). Fail-open - the hook must
// never block or panic the response, and its sink is async.
type AgenticLLMUsageHook func(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, req *schemas.AegisRequest, resp *schemas.AegisResponse)

// SetAgenticLLMUsageHook wires the agentic LLM-usage bridge for the compat
// surfaces. Server bootstrap calls this after the agentic runtime + completion
// handler are constructed so the OpenAI/Gemini/Anthropic-compat routes feed the
// Cost & Tokens panels identically to the direct /v1/chat/completions route.
func (g *GenericRouter) SetAgenticLLMUsageHook(hook AgenticLLMUsageHook) {
	g.agenticUsageHook = hook
}

// SetLargePayloadHook sets the hook for large payload detection and streaming.
// This is used by enterprise to inject large payload optimization without
// embedding the logic in the OSS router.
func (g *GenericRouter) SetLargePayloadHook(hook LargePayloadHook) {
	g.largePayloadHook = hook
}

// SetLargeResponseHook sets the hook for large response scanning.
// Enterprise uses this to inject Phase B usage extraction into the response stream
// without embedding scanning logic in the OSS router.
func (g *GenericRouter) SetLargeResponseHook(hook LargeResponseHook) {
	g.largeResponseHook = hook
}

// NewGenericRouter creates a new generic router with the given aegis client and route configurations.
// Each integration should create their own routes and pass them to this constructor.
func NewGenericRouter(client *aegis.Aegis, handlerStore lib.HandlerStore, routes []RouteConfig, passthroughCfg *PassthroughConfig, logger schemas.Logger) *GenericRouter {
	return &GenericRouter{
		client:         client,
		handlerStore:   handlerStore,
		routes:         routes,
		passthroughCfg: passthroughCfg,
		logger:         logger,
	}
}

// RegisterRoutes registers all configured routes on the given fasthttp router.
// This method implements the ExtensionRouter interface.
func (g *GenericRouter) RegisterRoutes(r *router.Router, middlewares ...schemas.AegisHTTPMiddleware) {
	for _, route := range g.routes {
		// Validate route configuration at startup to fail fast
		method := strings.ToUpper(route.Method)

		if route.GetRequestTypeInstance == nil {
			g.logger.Warn("route configuration is invalid: GetRequestTypeInstance cannot be nil for route " + route.Path)
			continue
		}

		// Test that GetRequestTypeInstance returns a valid instance
		if testInstance := route.GetRequestTypeInstance(context.Background()); testInstance == nil {
			g.logger.Warn("route configuration is invalid: GetRequestTypeInstance returned nil for route " + route.Path)
			continue
		}

		// Determine route type: inference, batch, file, container, or container file
		isBatchRoute := route.BatchRequestConverter != nil
		isFileRoute := route.FileRequestConverter != nil
		isContainerRoute := route.ContainerRequestConverter != nil
		isContainerFileRoute := route.ContainerFileRequestConverter != nil
		isInferenceRoute := !isBatchRoute && !isFileRoute && !isContainerRoute && !isContainerFileRoute

		// For inference routes, require RequestConverter
		if isInferenceRoute && route.RequestConverter == nil {
			g.logger.Warn("route configuration is invalid: RequestConverter cannot be nil for inference route " + route.Path)
			continue
		}

		if route.ErrorConverter == nil {
			g.logger.Warn("route configuration is invalid: ErrorConverter cannot be nil for route " + route.Path)
			continue
		}

		registerRequestTypeMiddleware := func(next fasthttp.RequestHandler) fasthttp.RequestHandler {
			return func(ctx *fasthttp.RequestCtx) {
				if route.GetHTTPRequestType != nil {
					ctx.SetUserValue(schemas.AegisContextKeyHTTPRequestType, route.GetHTTPRequestType(ctx))
				}
				next(ctx)
			}
		}

		// Create a fresh middlewares list for this route (don't mutate the original)
		// This ensures each route only has its own middleware plus the originally passed middlewares
		routeMiddlewares := append([]schemas.AegisHTTPMiddleware{registerRequestTypeMiddleware}, middlewares...)

		handler := g.createHandler(route)
		switch method {
		case fasthttp.MethodPost:
			r.POST(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...))
		case fasthttp.MethodGet:
			r.GET(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...))
		case fasthttp.MethodPut:
			r.PUT(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...))
		case fasthttp.MethodDelete:
			r.DELETE(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...))
		case fasthttp.MethodHead:
			r.HEAD(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...))
		default:
			r.POST(route.Path, lib.ChainMiddlewares(handler, routeMiddlewares...)) // Default to POST
		}
	}

	if g.passthroughCfg != nil {
		catchAll := lib.ChainMiddlewares(g.handlePassthrough, middlewares...)
		// Register for all methods that need forwarding
		for _, method := range []string{fasthttp.MethodGet, fasthttp.MethodPost, fasthttp.MethodPut, fasthttp.MethodDelete, fasthttp.MethodPatch, fasthttp.MethodHead} {
			for _, prefix := range g.passthroughCfg.StripPrefix {
				r.Handle(method, prefix+"/{path:*}", catchAll)
			}
		}
	}
}

// createHandler creates a fasthttp handler for the given route configuration.
// The handler follows this flow:
// 1. Parse JSON request body into the configured request type (for methods that expect bodies)
// 2. Execute pre-callback (if configured) for request modification/validation
// 3. Convert request to AegisRequest using the configured converter
// 4. Execute the request through Aegis (streaming or non-streaming)
// 5. Execute post-callback (if configured) for response modification
// 6. Convert and send the response using the configured response converter
func (g *GenericRouter) createHandler(config RouteConfig) fasthttp.RequestHandler {
	return func(ctx *fasthttp.RequestCtx) {
		method := string(ctx.Method())

		// Parse request body into the integration-specific request type
		// Note: config validation is performed at startup in RegisterRoutes
		req := config.GetRequestTypeInstance(ctx)
		var rawBody []byte

		// Execute the request through Aegis
		aegisCtx, cancel := lib.ConvertToAegisContext(ctx, g.handlerStore.ShouldAllowDirectKeys(), g.handlerStore.GetHeaderMatcher())

		// Set integration type to context
		aegisCtx.SetValue(schemas.AegisContextKeyIntegrationType, string(config.Type))

		// Set available providers to context
		availableProviders := g.handlerStore.GetAvailableProviders()
		aegisCtx.SetValue(schemas.AegisContextKeyAvailableProviders, availableProviders)

		// Async retrieve: check x-bf-async-id header early (before body parsing)
		if asyncID := string(ctx.Request.Header.Peek(schemas.AsyncHeaderGetID)); asyncID != "" {
			defer cancel()
			g.handleAsyncRetrieve(ctx, config, aegisCtx)
			return
		}

		// Parse request body based on configuration
		if method != fasthttp.MethodGet && method != fasthttp.MethodHead {
			// Hook executes before JSON parsing so large requests can remain streaming.
			isLargePayload := false
			if g.largePayloadHook != nil {
				var err error
				isLargePayload, err = g.largePayloadHook(ctx, aegisCtx, config.Type)
				if err != nil {
					cancel()
					g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "large payload detection failed"))
					return
				}
			}

			if isLargePayload {
				// Large payload mode: body streams directly to provider via
				// AegisContextKeyLargePayloadReader. Skip all body parsing
				// (JSON and multipart) - metadata was already extracted by the hook.
			} else if config.RequestParser != nil {
				// Use custom parser (e.g., for multipart/form-data)
				if err := config.RequestParser(ctx, req); err != nil {
					cancel()
					g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to parse request"))
					return
				}
			} else {
				// Use default JSON parsing
				rawBody = ctx.Request.Body()
				if len(rawBody) > 0 {
					if err := sonic.Unmarshal(rawBody, req); err != nil {
						cancel()
						g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "Invalid JSON"))
						return
					}
				}
			}

			// Extract the "extra_params" JSON key when passthrough is
			// explicitly enabled via x-bf-passthrough-extra-params: true.
			// Provider-specific fields (e.g. Bedrock guardrailConfig)
			// must be nested under "extra_params" in the request body.
			// Runs after both RequestParser and default JSON paths.
			if !isLargePayload && aegisCtx.Value(schemas.AegisContextKeyPassthroughExtraParams) == true {
				if rws, ok := req.(RequestWithSettableExtraParams); ok {
					if rawBody == nil {
						rawBody = ctx.Request.Body()
					}
					if len(rawBody) > 0 {
						var wrapper struct {
							ExtraParams map[string]interface{} `json:"extra_params"`
						}
						if err := sonic.Unmarshal(rawBody, &wrapper); err == nil && len(wrapper.ExtraParams) > 0 {
							rws.SetExtraParams(wrapper.ExtraParams)
						}
					}
				}
			}
		}

		// Execute pre-request callback if configured
		// This is typically used for extracting data from URL parameters
		// or performing request validation after parsing
		if config.PreCallback != nil {
			if err := config.PreCallback(ctx, aegisCtx, req); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute pre-request callback: "+err.Error()))
				return
			}
		}

		// Execute short-circuit handler if configured.
		// If it returns handled=true the callback has already written a response
		// to ctx and we return immediately, bypassing the Aegis flow entirely.
		if config.ShortCircuit != nil {
			handled, err := config.ShortCircuit(ctx, aegisCtx, req)
			if err != nil {
				defer cancel()
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "short-circuit handler error: "+err.Error()))
				return
			}
			if handled {
				defer cancel()
				return
			}
		}

		// Handle batch requests if BatchRequestConverter is set
		// GenAI has two cases: (1) Dedicated batch routes (list/retrieve) have only BatchRequestConverter - always use batch path.
		// (2) The models path has both BatchRequestConverter and RequestConverter - use batch path only for batch create.
		isGenAIBatchCreate := config.Type == RouteConfigTypeGenAI && aegisCtx.Value(isGeminiBatchCreateRequestContextKey) != nil
		useBatchPath := config.BatchRequestConverter != nil && (config.RequestConverter == nil || config.Type != RouteConfigTypeGenAI || isGenAIBatchCreate)
		if useBatchPath {
			defer cancel()
			batchReq, err := config.BatchRequestConverter(aegisCtx, req)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert batch request"))
				return
			}
			if batchReq == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch request"))
				return
			}
			g.handleBatchRequest(ctx, config, req, batchReq, aegisCtx)
			return
		}
		// Handle file requests if FileRequestConverter is set
		if config.FileRequestConverter != nil {
			defer cancel()
			fileReq, err := config.FileRequestConverter(aegisCtx, req)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert file request"))
				return
			}
			if fileReq == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file request"))
				return
			}
			g.handleFileRequest(ctx, config, req, fileReq, aegisCtx)
			return
		}

		// Handle container requests if ContainerRequestConverter is set
		if config.ContainerRequestConverter != nil {
			defer cancel()
			containerReq, err := config.ContainerRequestConverter(aegisCtx, req)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert container request"))
				return
			}
			if containerReq == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container request"))
				return
			}
			g.handleContainerRequest(ctx, config, req, containerReq, aegisCtx)
			return
		}

		// Handle container file requests if ContainerFileRequestConverter is set
		if config.ContainerFileRequestConverter != nil {
			defer cancel()
			containerFileReq, err := config.ContainerFileRequestConverter(aegisCtx, req)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert container file request"))
				return
			}
			if containerFileReq == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file request"))
				return
			}
			g.handleContainerFileRequest(ctx, config, req, containerFileReq, aegisCtx)
			return
		}

		// Convert the integration-specific request to Aegis format (inference requests)
		aegisReq, err := config.RequestConverter(aegisCtx, req)
		if err != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert request to Aegis format"))
			return
		}
		if aegisReq == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid request"))
			return
		}
		if sendRawRequestBody, ok := (*aegisCtx).Value(schemas.AegisContextKeyUseRawRequestBody).(bool); ok && sendRawRequestBody {
			aegisReq.SetRawRequestBody(rawBody)
		}

		// Extract and parse fallbacks from the request if present
		if err := g.extractAndParseFallbacks(req, aegisReq); err != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to parse fallbacks: "+err.Error()))
			return
		}

		// Async create: check x-bf-async header (needs parsed aegisReq)
		if string(ctx.Request.Header.Peek(schemas.AsyncHeaderCreate)) != "" {
			defer cancel()
			g.handleAsyncCreate(ctx, config, req, aegisReq, aegisCtx)
			return
		}

		// Check if streaming is requested
		isStreaming := false
		if streamingReq, ok := req.(StreamingRequest); ok {
			isStreaming = streamingReq.IsStreamingRequested()
		}

		if isStreaming {
			g.handleStreamingRequest(ctx, config, aegisReq, aegisCtx, cancel)
		} else {
			defer cancel() // Ensure cleanup on function exit
			g.handleNonStreamingRequest(ctx, config, req, aegisReq, aegisCtx)
		}
	}
}

// handleNonStreamingRequest handles regular (non-streaming) requests
func (g *GenericRouter) handleNonStreamingRequest(ctx *fasthttp.RequestCtx, config RouteConfig, req interface{}, aegisReq *schemas.AegisRequest, aegisCtx *schemas.AegisContext) {
	// Use the cancellable context from ConvertToAegisContext
	// While we can't detect client disconnects until we try to write, having a cancellable context
	// allows providers that check ctx.Done() to cancel early if needed. This is less critical than
	// streaming requests (where we actively detect write errors), but still provides a mechanism
	// for providers to respect cancellation.
	var response interface{}

	var err error

	var providerResponseHeaders map[string]string

	switch {
	case aegisReq.ListModelsRequest != nil:
		// Get provider from header - if not set or "all", list from all providers
		// Otherwise, list models from the specified provider
		listModelsProvider := strings.ToLower(string(ctx.Request.Header.Peek("x-bf-list-models-provider")))

		var listModelsResponse *schemas.AegisListModelsResponse
		var aegisErr *schemas.AegisError

		if listModelsProvider == "" || listModelsProvider == "all" {
			// No specific provider requested - list from all providers
			listModelsResponse, aegisErr = g.client.ListAllModels(aegisCtx, aegisReq.ListModelsRequest)
		} else {
			// Specific provider requested - override the provider in the request
			aegisReq.ListModelsRequest.Provider = schemas.ModelProvider(listModelsProvider)
			listModelsResponse, aegisErr = g.client.ListModelsRequest(aegisCtx, aegisReq.ListModelsRequest)
		}

		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, listModelsResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if listModelsResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		response, err = config.ListModelsResponseConverter(aegisCtx, listModelsResponse)
		providerResponseHeaders = listModelsResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.TextCompletionRequest != nil:
		textCompletionResponse, aegisErr := g.client.TextCompletionRequest(aegisCtx, aegisReq.TextCompletionRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, textCompletionResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if textCompletionResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if g.agenticUsageHook != nil {
			g.agenticUsageHook(ctx, aegisCtx, aegisReq, &schemas.AegisResponse{TextCompletionResponse: textCompletionResponse})
		}
		if g.agenticCacheHook != nil {
			g.agenticCacheHook(ctx, aegisCtx, &schemas.AegisResponse{TextCompletionResponse: textCompletionResponse})
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.TextResponseConverter(aegisCtx, textCompletionResponse)
		providerResponseHeaders = textCompletionResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.ChatRequest != nil:
		chatResponse, aegisErr := g.client.ChatCompletionRequest(aegisCtx, aegisReq.ChatRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, chatResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if chatResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if g.agenticUsageHook != nil {
			g.agenticUsageHook(ctx, aegisCtx, aegisReq, &schemas.AegisResponse{ChatResponse: chatResponse})
		}
		if g.agenticCacheHook != nil {
			g.agenticCacheHook(ctx, aegisCtx, &schemas.AegisResponse{ChatResponse: chatResponse})
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.ChatResponseConverter(aegisCtx, chatResponse)
		providerResponseHeaders = chatResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.ResponsesRequest != nil:
		responsesResponse, aegisErr := g.client.ResponsesRequest(aegisCtx, aegisReq.ResponsesRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, responsesResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if responsesResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if g.agenticUsageHook != nil {
			g.agenticUsageHook(ctx, aegisCtx, aegisReq, &schemas.AegisResponse{ResponsesResponse: responsesResponse})
		}
		if g.agenticCacheHook != nil {
			g.agenticCacheHook(ctx, aegisCtx, &schemas.AegisResponse{ResponsesResponse: responsesResponse})
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.ResponsesResponseConverter(aegisCtx, responsesResponse)
		providerResponseHeaders = responsesResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.EmbeddingRequest != nil:
		embeddingResponse, aegisErr := g.client.EmbeddingRequest(aegisCtx, aegisReq.EmbeddingRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, embeddingResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if embeddingResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}
		providerResponseHeaders = embeddingResponse.ExtraFields.ProviderResponseHeaders
		// Convert Aegis response to integration-specific format and send
		response, err = config.EmbeddingResponseConverter(aegisCtx, embeddingResponse)
	case aegisReq.RerankRequest != nil:
		rerankResponse, aegisErr := g.client.RerankRequest(aegisCtx, aegisReq.RerankRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, rerankResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if rerankResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}
		providerResponseHeaders = rerankResponse.ExtraFields.ProviderResponseHeaders
		if config.RerankResponseConverter != nil {
			response, err = config.RerankResponseConverter(aegisCtx, rerankResponse)
		} else {
			response = rerankResponse
		}

	case aegisReq.SpeechRequest != nil:
		speechResponse, aegisErr := g.client.SpeechRequest(aegisCtx, aegisReq.SpeechRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, speechResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if speechResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		providerResponseHeaders = speechResponse.ExtraFields.ProviderResponseHeaders

		if g.tryStreamLargeResponse(ctx, aegisCtx) {
			return
		}

		if config.SpeechResponseConverter != nil {
			response, err = config.SpeechResponseConverter(aegisCtx, speechResponse)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert speech response"))
				return
			}
			g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
			return
		} else {
			ctx.Response.Header.Set("Content-Type", "audio/mpeg")
			ctx.Response.Header.Set("Content-Disposition", "attachment; filename=speech.mp3")
			ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(speechResponse.Audio)))
			ctx.Response.SetBody(speechResponse.Audio)
			return
		}
	case aegisReq.TranscriptionRequest != nil:
		transcriptionResponse, aegisErr := g.client.TranscriptionRequest(aegisCtx, aegisReq.TranscriptionRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, transcriptionResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if transcriptionResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if g.tryStreamLargeResponse(ctx, aegisCtx) {
			return
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.TranscriptionResponseConverter(aegisCtx, transcriptionResponse)
		providerResponseHeaders = transcriptionResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.ImageGenerationRequest != nil:
		imageGenerationResponse, aegisErr := g.client.ImageGenerationRequest(aegisCtx, aegisReq.ImageGenerationRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, imageGenerationResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if imageGenerationResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.ImageGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing ImageGenerationResponseConverter for integration"))
			return
		}

		if g.tryStreamLargeResponse(ctx, aegisCtx) {
			return
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.ImageGenerationResponseConverter(aegisCtx, imageGenerationResponse)
		providerResponseHeaders = imageGenerationResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.ImageEditRequest != nil:
		imageEditResponse, aegisErr := g.client.ImageEditRequest(aegisCtx, aegisReq.ImageEditRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, imageEditResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if imageEditResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.ImageGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing ImageGenerationResponseConverter for integration"))
			return
		}

		if g.tryStreamLargeResponse(ctx, aegisCtx) {
			return
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.ImageGenerationResponseConverter(aegisCtx, imageEditResponse)
		providerResponseHeaders = imageEditResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.ImageVariationRequest != nil:
		imageVariationResponse, aegisErr := g.client.ImageVariationRequest(aegisCtx, aegisReq.ImageVariationRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, imageVariationResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if imageVariationResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.ImageGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing ImageGenerationResponseConverter for integration"))
			return
		}

		if g.tryStreamLargeResponse(ctx, aegisCtx) {
			return
		}

		// Convert Aegis response to integration-specific format and send
		response, err = config.ImageGenerationResponseConverter(aegisCtx, imageVariationResponse)
		providerResponseHeaders = imageVariationResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.VideoGenerationRequest != nil:
		videoGenerationResponse, aegisErr := g.client.VideoGenerationRequest(aegisCtx, aegisReq.VideoGenerationRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoGenerationResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoGenerationResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoGenerationResponseConverter for integration"))
			return
		}

		response, err = config.VideoGenerationResponseConverter(aegisCtx, videoGenerationResponse)
		providerResponseHeaders = videoGenerationResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.VideoRetrieveRequest != nil:
		videoRetrieveResponse, aegisErr := g.client.VideoRetrieveRequest(aegisCtx, aegisReq.VideoRetrieveRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoRetrieveResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoRetrieveResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoGenerationResponseConverter for integration"))
			return
		}
		response, err = config.VideoGenerationResponseConverter(aegisCtx, videoRetrieveResponse)
		providerResponseHeaders = videoRetrieveResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.VideoDownloadRequest != nil:
		videoDownloadResponse, aegisErr := g.client.VideoDownloadRequest(aegisCtx, aegisReq.VideoDownloadRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoDownloadResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoDownloadResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoDownloadResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoDownloadResponseConverter for integration"))
			return
		}

		response, err = config.VideoDownloadResponseConverter(aegisCtx, videoDownloadResponse)
		providerResponseHeaders = videoDownloadResponse.ExtraFields.ProviderResponseHeaders

		// If converter returns binary content, write directly with content-type.
		if err == nil {
			if rawBytes, ok := response.([]byte); ok {
				contentType := videoDownloadResponse.ContentType
				if contentType == "" {
					contentType = "application/octet-stream"
				}
				ctx.Response.Header.Set("Content-Type", contentType)
				ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(rawBytes)))
				ctx.Response.SetBody(rawBytes)
				return
			}
		}
	case aegisReq.VideoDeleteRequest != nil:
		videoDeleteResponse, aegisErr := g.client.VideoDeleteRequest(aegisCtx, aegisReq.VideoDeleteRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoDeleteResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoDeleteResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoDeleteResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoDeleteResponseConverter for integration"))
			return
		}

		response, err = config.VideoDeleteResponseConverter(aegisCtx, videoDeleteResponse)
		providerResponseHeaders = videoDeleteResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.VideoRemixRequest != nil:
		videoRemixResponse, aegisErr := g.client.VideoRemixRequest(aegisCtx, aegisReq.VideoRemixRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoRemixResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoRemixResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoGenerationResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoGenerationResponseConverter for integration"))
			return
		}

		response, err = config.VideoGenerationResponseConverter(aegisCtx, videoRemixResponse)
		providerResponseHeaders = videoRemixResponse.ExtraFields.ProviderResponseHeaders
	case aegisReq.VideoListRequest != nil:

		// extract provider from header
		providerHeader := strings.ToLower(string(ctx.Request.Header.Peek("x-bf-video-list-provider")))
		if providerHeader != "" {
			aegisReq.VideoListRequest.Provider = schemas.ModelProvider(providerHeader)
		} else if aegisReq.VideoListRequest.Provider == "" {
			aegisReq.VideoListRequest.Provider = schemas.OpenAI
		}
		videoListResponse, aegisErr := g.client.VideoListRequest(aegisCtx, aegisReq.VideoListRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, videoListResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if videoListResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		if config.VideoListResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "missing VideoListResponseConverter for integration"))
			return
		}

		response, err = config.VideoListResponseConverter(aegisCtx, videoListResponse)
		providerResponseHeaders = videoListResponse.ExtraFields.ProviderResponseHeaders

	case aegisReq.CountTokensRequest != nil:
		countTokensResponse, aegisErr := g.client.CountTokensRequest(aegisCtx, aegisReq.CountTokensRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}

		// Execute post-request callback if configured
		// This is typically used for response modification or additional processing
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, countTokensResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}

		if countTokensResponse == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Aegis response is nil after post-request callback"))
			return
		}

		// Convert Aegis response to integration-specific format and send
		if config.CountTokensResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "CountTokensResponseConverter not configured"))
			return
		}
		response, err = config.CountTokensResponseConverter(aegisCtx, countTokensResponse)
		providerResponseHeaders = countTokensResponse.ExtraFields.ProviderResponseHeaders
	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Invalid request type"))
		return
	}

	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to encode response"))
		return
	}

	// Forward provider response headers only after conversion succeeds
	for key, value := range providerResponseHeaders {
		ctx.Response.Header.Set(key, value)
	}

	if g.tryStreamLargeResponse(ctx, aegisCtx) {
		return
	}

	g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
}

// --- Async integration handlers ---

// handleAsyncCreate submits an async job for the current inference request.
// It stores the raw Aegis response in the DB; the response converter is applied at retrieval time.
func (g *GenericRouter) handleAsyncCreate(
	ctx *fasthttp.RequestCtx,
	config RouteConfig,
	req interface{},
	aegisReq *schemas.AegisRequest,
	aegisCtx *schemas.AegisContext,
) {
	executor := g.handlerStore.GetAsyncJobExecutor()
	if executor == nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(nil, "async operations not available: logs store not configured"))
		return
	}

	// Reject streaming + async
	if streamingReq, ok := req.(StreamingRequest); ok && streamingReq.IsStreamingRequested() {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(nil, "streaming is not supported for async requests"))
		return
	}

	// Reject non-inference routes (batch, file, container)
	if config.BatchRequestConverter != nil || config.FileRequestConverter != nil ||
		config.ContainerRequestConverter != nil || config.ContainerFileRequestConverter != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(nil, "async is not supported for batch, file, or container operations"))
		return
	}

	switch config.GetHTTPRequestType(ctx) {
	case schemas.ChatCompletionRequest:
		if config.AsyncChatResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "async operation is not supported on this route"))
			return
		}
	case schemas.ResponsesRequest:
		if config.AsyncResponsesResponseConverter == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "async operation is not supported on this route"))
			return
		}
	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "async operation is not supported on this route"))
		return
	}

	operationType := config.GetHTTPRequestType(ctx)
	vkValue := getVirtualKeyFromAegisContext(aegisCtx)
	resultTTL := getResultTTLFromHeaderWithDefault(ctx, g.handlerStore.GetAsyncJobResultTTL())

	// The operation closure runs the Aegis client call in the background.
	// It returns the raw typed Aegis response (NOT provider-converted).
	// The response converter is applied at retrieval time via handleAsyncRetrieve.
	operation := func(bgCtx *schemas.AegisContext) (interface{}, *schemas.AegisError) {
		switch {
		case aegisReq.ChatRequest != nil:
			return g.client.ChatCompletionRequest(bgCtx, aegisReq.ChatRequest)
		case aegisReq.ResponsesRequest != nil:
			return g.client.ResponsesRequest(bgCtx, aegisReq.ResponsesRequest)
		default:
			return nil, newAegisError(nil, "unsupported request type for async execution")
		}
	}

	job, err := executor.SubmitJob(aegisCtx, vkValue, resultTTL, operation, operationType)
	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(err, "failed to create async job"))
		return
	}

	g.handleAsyncJobResponse(ctx, aegisCtx, config, job)
	return
}

// handleAsyncRetrieve retrieves an async job by ID and returns the response
// using the route's response converter for completed jobs.
func (g *GenericRouter) handleAsyncRetrieve(
	ctx *fasthttp.RequestCtx,
	config RouteConfig,
	aegisCtx *schemas.AegisContext,
) {
	executor := g.handlerStore.GetAsyncJobExecutor()
	if executor == nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(nil, "async operations not available: logs store not configured"))
		return
	}

	jobID := string(ctx.Request.Header.Peek(schemas.AsyncHeaderGetID))
	if jobID == "" {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(nil, "x-bf-async-id header value is empty"))
		return
	}

	vkValue := getVirtualKeyFromAegisContext(aegisCtx)

	job, err := executor.RetrieveJob(aegisCtx, jobID, vkValue, config.GetHTTPRequestType(ctx))
	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter,
			newAegisError(err, "job not found or expired"))
		return
	}

	g.handleAsyncJobResponse(ctx, aegisCtx, config, job)
	return
}

func (g *GenericRouter) handleAsyncJobResponse(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, config RouteConfig, job *logstore.AsyncJob) {
	ctx.SetContentType("application/json")

	resp := job.ToResponse()

	switch job.Status {
	case schemas.AsyncJobStatusPending, schemas.AsyncJobStatusProcessing, schemas.AsyncJobStatusCompleted:
		switch job.RequestType {
		case schemas.ChatCompletionRequest:
			if config.AsyncChatResponseConverter == nil || config.ChatResponseConverter == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "async operation is not supported on this route"))
				return
			}
			response, extraHeaders, err := config.AsyncChatResponseConverter(aegisCtx, resp, config.ChatResponseConverter)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert async chat response"))
				return
			}
			g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, extraHeaders)
			return
		case schemas.ResponsesRequest:
			if config.AsyncResponsesResponseConverter == nil || config.ResponsesResponseConverter == nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "either async responses response converter or responses response converter not configured"))
				return
			}
			response, extraHeaders, err := config.AsyncResponsesResponseConverter(aegisCtx, resp, config.ResponsesResponseConverter)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert async responses response"))
				return
			}
			g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, extraHeaders)
			return
		default:
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "unknown request type"))
			return
		}

	case schemas.AsyncJobStatusFailed:
		var err schemas.AegisError
		// Deserialize the stored AegisError and send through provider error converter
		if job.Error != "" {
			if unmarshalErr := sonic.Unmarshal([]byte(job.Error), &err); unmarshalErr != nil {
				// If unmarshal fails, create a basic error with the raw error string
				err = schemas.AegisError{
					Error: &schemas.ErrorField{
						Message: job.Error,
					},
				}
			}
		}
		g.sendError(ctx, aegisCtx, config.ErrorConverter, &err)
	}
}

// handleBatchRequest handles batch API requests (create, list, retrieve, cancel, results)
func (g *GenericRouter) handleBatchRequest(ctx *fasthttp.RequestCtx, config RouteConfig, req interface{}, batchReq *BatchRequest, aegisCtx *schemas.AegisContext) {
	var response interface{}
	var err error

	switch batchReq.Type {
	case schemas.BatchCreateRequest:
		if batchReq.CreateRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch create request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchCreateRequest(aegisCtx, batchReq.CreateRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchCreateResponseConverter != nil {
			response, err = config.BatchCreateResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}

	case schemas.BatchListRequest:
		if batchReq.ListRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch list request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchListRequest(aegisCtx, batchReq.ListRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchListResponseConverter != nil {
			response, err = config.BatchListResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}

	case schemas.BatchRetrieveRequest:
		if batchReq.RetrieveRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch retrieve request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchRetrieveRequest(aegisCtx, batchReq.RetrieveRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchRetrieveResponseConverter != nil {
			response, err = config.BatchRetrieveResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}

	case schemas.BatchCancelRequest:
		if batchReq.CancelRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch cancel request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchCancelRequest(aegisCtx, batchReq.CancelRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchCancelResponseConverter != nil {
			response, err = config.BatchCancelResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}
	case schemas.BatchDeleteRequest:
		if batchReq.DeleteRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch delete request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchDeleteRequest(aegisCtx, batchReq.DeleteRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchDeleteResponseConverter != nil {
			response, err = config.BatchDeleteResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}

	case schemas.BatchResultsRequest:
		if batchReq.ResultsRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid batch results request"))
			return
		}
		batchResponse, aegisErr := g.client.BatchResultsRequest(aegisCtx, batchReq.ResultsRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, batchResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.BatchResultsResponseConverter != nil {
			response, err = config.BatchResultsResponseConverter(aegisCtx, batchResponse)
		} else {
			response = batchResponse
		}

	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Unknown batch request type"))
		return
	}

	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert batch response"))
		return
	}

	g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
}

// handleFileRequest handles file API requests (upload, list, retrieve, delete, content)
func (g *GenericRouter) handleFileRequest(ctx *fasthttp.RequestCtx, config RouteConfig, req interface{}, fileReq *FileRequest, aegisCtx *schemas.AegisContext) {

	var response interface{}
	var err error

	switch fileReq.Type {
	case schemas.FileUploadRequest:
		if fileReq.UploadRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file upload request"))
			return
		}
		fileResponse, aegisErr := g.client.FileUploadRequest(aegisCtx, fileReq.UploadRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, fileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.FileUploadResponseConverter != nil {
			response, err = config.FileUploadResponseConverter(aegisCtx, fileResponse)
		} else {
			response = fileResponse
		}

	case schemas.FileListRequest:
		if fileReq.ListRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file list request"))
			return
		}
		fileResponse, aegisErr := g.client.FileListRequest(aegisCtx, fileReq.ListRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, fileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.FileListResponseConverter != nil {
			response, err = config.FileListResponseConverter(aegisCtx, fileResponse)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert file list response"))
				return
			}
			// Handle raw byte responses (e.g., XML for S3 APIs)
			if rawBytes, ok := response.([]byte); ok {
				ctx.SetBody(rawBytes)
				return
			}
		} else {
			response = fileResponse
		}

	case schemas.FileRetrieveRequest:
		if fileReq.RetrieveRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file retrieve request"))
			return
		}
		fileResponse, aegisErr := g.client.FileRetrieveRequest(aegisCtx, fileReq.RetrieveRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, fileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.FileRetrieveResponseConverter != nil {
			response, err = config.FileRetrieveResponseConverter(aegisCtx, fileResponse)
		} else {
			response = fileResponse
		}

	case schemas.FileDeleteRequest:
		if fileReq.DeleteRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file delete request"))
			return
		}
		fileResponse, aegisErr := g.client.FileDeleteRequest(aegisCtx, fileReq.DeleteRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, fileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.FileDeleteResponseConverter != nil {
			response, err = config.FileDeleteResponseConverter(aegisCtx, fileResponse)
		} else {
			response = fileResponse
		}

	case schemas.FileContentRequest:
		if fileReq.ContentRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid file content request"))
			return
		}
		fileResponse, aegisErr := g.client.FileContentRequest(aegisCtx, fileReq.ContentRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, fileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		// For file content, handle binary response specially if no converter is set
		if config.FileContentResponseConverter != nil {
			response, err = config.FileContentResponseConverter(aegisCtx, fileResponse)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert file content response"))
				return
			}
			// Check if response is raw bytes - write directly without JSON encoding
			if rawBytes, ok := response.([]byte); ok {
				ctx.Response.Header.Set("Content-Type", fileResponse.ContentType)
				ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(rawBytes)))
				ctx.Response.SetBody(rawBytes)
			} else {
				g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
			}
		} else {
			// Return raw file content
			ctx.Response.Header.Set("Content-Type", fileResponse.ContentType)
			ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(fileResponse.Content)))
			ctx.Response.SetBody(fileResponse.Content)
		}
		return

	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Unknown file request type"))
		return
	}

	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert file response"))
		return
	}

	// If response is nil, PostCallback has set headers/status - return without body
	if response == nil {
		return
	}

	g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
}

// handleContainerRequest handles container API requests (create, list, retrieve, delete)
func (g *GenericRouter) handleContainerRequest(ctx *fasthttp.RequestCtx, config RouteConfig, req interface{}, containerReq *ContainerRequest, aegisCtx *schemas.AegisContext) {
	var response interface{}
	var err error

	switch containerReq.Type {
	case schemas.ContainerCreateRequest:
		if containerReq.CreateRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container create request"))
			return
		}
		containerResponse, aegisErr := g.client.ContainerCreateRequest(aegisCtx, containerReq.CreateRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerCreateResponseConverter != nil {
			response, err = config.ContainerCreateResponseConverter(aegisCtx, containerResponse)
		} else {
			response = containerResponse
		}

	case schemas.ContainerListRequest:
		if containerReq.ListRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container list request"))
			return
		}
		containerResponse, aegisErr := g.client.ContainerListRequest(aegisCtx, containerReq.ListRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerListResponseConverter != nil {
			response, err = config.ContainerListResponseConverter(aegisCtx, containerResponse)
		} else {
			response = containerResponse
		}

	case schemas.ContainerRetrieveRequest:
		if containerReq.RetrieveRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container retrieve request"))
			return
		}
		containerResponse, aegisErr := g.client.ContainerRetrieveRequest(aegisCtx, containerReq.RetrieveRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerRetrieveResponseConverter != nil {
			response, err = config.ContainerRetrieveResponseConverter(aegisCtx, containerResponse)
		} else {
			response = containerResponse
		}

	case schemas.ContainerDeleteRequest:
		if containerReq.DeleteRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container delete request"))
			return
		}
		containerResponse, aegisErr := g.client.ContainerDeleteRequest(aegisCtx, containerReq.DeleteRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerDeleteResponseConverter != nil {
			response, err = config.ContainerDeleteResponseConverter(aegisCtx, containerResponse)
		} else {
			response = containerResponse
		}

	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Unknown container request type"))
		return
	}

	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert container response"))
		return
	}

	g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
}

// handleContainerFileRequest handles container file API requests (create, list, retrieve, content, delete)
func (g *GenericRouter) handleContainerFileRequest(ctx *fasthttp.RequestCtx, config RouteConfig, req interface{}, containerFileReq *ContainerFileRequest, aegisCtx *schemas.AegisContext) {
	var response interface{}
	var err error

	switch containerFileReq.Type {
	case schemas.ContainerFileCreateRequest:
		if containerFileReq.CreateRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file create request"))
			return
		}
		containerFileResponse, aegisErr := g.client.ContainerFileCreateRequest(aegisCtx, containerFileReq.CreateRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerFileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerFileCreateResponseConverter != nil {
			response, err = config.ContainerFileCreateResponseConverter(aegisCtx, containerFileResponse)
		} else {
			response = containerFileResponse
		}

	case schemas.ContainerFileListRequest:
		if containerFileReq.ListRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file list request"))
			return
		}
		containerFileResponse, aegisErr := g.client.ContainerFileListRequest(aegisCtx, containerFileReq.ListRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerFileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerFileListResponseConverter != nil {
			response, err = config.ContainerFileListResponseConverter(aegisCtx, containerFileResponse)
		} else {
			response = containerFileResponse
		}

	case schemas.ContainerFileRetrieveRequest:
		if containerFileReq.RetrieveRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file retrieve request"))
			return
		}
		containerFileResponse, aegisErr := g.client.ContainerFileRetrieveRequest(aegisCtx, containerFileReq.RetrieveRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerFileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerFileRetrieveResponseConverter != nil {
			response, err = config.ContainerFileRetrieveResponseConverter(aegisCtx, containerFileResponse)
		} else {
			response = containerFileResponse
		}

	case schemas.ContainerFileContentRequest:
		if containerFileReq.ContentRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file content request"))
			return
		}
		containerFileResponse, aegisErr := g.client.ContainerFileContentRequest(aegisCtx, containerFileReq.ContentRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerFileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		// For content requests, handle binary response specially if converter is set
		if config.ContainerFileContentResponseConverter != nil {
			response, err = config.ContainerFileContentResponseConverter(aegisCtx, containerFileResponse)
			if err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert container file content response"))
				return
			}
			// Check if response is raw bytes - write directly without JSON encoding
			if rawBytes, ok := response.([]byte); ok {
				ctx.Response.Header.Set("Content-Type", containerFileResponse.ContentType)
				ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(rawBytes)))
				ctx.Response.SetBody(rawBytes)
			} else {
				g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
			}
		} else {
			// Return raw binary content
			ctx.Response.Header.Set("Content-Type", containerFileResponse.ContentType)
			ctx.Response.Header.Set("Content-Length", strconv.Itoa(len(containerFileResponse.Content)))
			ctx.Response.SetBody(containerFileResponse.Content)
		}
		return

	case schemas.ContainerFileDeleteRequest:
		if containerFileReq.DeleteRequest == nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "invalid container file delete request"))
			return
		}
		containerFileResponse, aegisErr := g.client.ContainerFileDeleteRequest(aegisCtx, containerFileReq.DeleteRequest)
		if aegisErr != nil {
			g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
			return
		}
		if config.PostCallback != nil {
			if err := config.PostCallback(ctx, req, containerFileResponse); err != nil {
				g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to execute post-request callback"))
				return
			}
		}
		if config.ContainerFileDeleteResponseConverter != nil {
			response, err = config.ContainerFileDeleteResponseConverter(aegisCtx, containerFileResponse)
		} else {
			response = containerFileResponse
		}

	default:
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "Unknown container file request type"))
		return
	}

	if err != nil {
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(err, "failed to convert container file response"))
		return
	}

	g.sendSuccess(ctx, aegisCtx, config.ErrorConverter, response, nil)
}

// handleStreamingRequest handles streaming requests using Server-Sent Events (SSE)
func (g *GenericRouter) handleStreamingRequest(ctx *fasthttp.RequestCtx, config RouteConfig, aegisReq *schemas.AegisRequest, aegisCtx *schemas.AegisContext, cancel context.CancelFunc) {
	// Use the cancellable context from ConvertToAegisContext
	// ctx.Done() never fires here in practice: fasthttp.RequestCtx.Done only closes when the whole server shuts down, not when an individual connection drops.
	// As a result we'll leave the provider stream running until it naturally completes, even if the client went away (write error, network drop, etc.).
	// That keeps goroutines and upstream tokens alive long after the SSE writer has exited.
	//
	// We now get a cancellable context from ConvertToAegisContext so we can cancel the upstream stream immediately when the client disconnects.
	var stream chan *schemas.AegisStreamChunk
	var aegisErr *schemas.AegisError

	// Handle different request types
	if aegisReq.TextCompletionRequest != nil {
		stream, aegisErr = g.client.TextCompletionStreamRequest(aegisCtx, aegisReq.TextCompletionRequest)
	} else if aegisReq.ChatRequest != nil {
		stream, aegisErr = g.client.ChatCompletionStreamRequest(aegisCtx, aegisReq.ChatRequest)
	} else if aegisReq.ResponsesRequest != nil {
		stream, aegisErr = g.client.ResponsesStreamRequest(aegisCtx, aegisReq.ResponsesRequest)
	} else if aegisReq.SpeechRequest != nil {
		stream, aegisErr = g.client.SpeechStreamRequest(aegisCtx, aegisReq.SpeechRequest)
	} else if aegisReq.TranscriptionRequest != nil {
		stream, aegisErr = g.client.TranscriptionStreamRequest(aegisCtx, aegisReq.TranscriptionRequest)
	} else if aegisReq.ImageGenerationRequest != nil {
		stream, aegisErr = g.client.ImageGenerationStreamRequest(aegisCtx, aegisReq.ImageGenerationRequest)
	} else if aegisReq.ImageEditRequest != nil {
		stream, aegisErr = g.client.ImageEditStreamRequest(aegisCtx, aegisReq.ImageEditRequest)
	}

	// Provider error before streaming started - return proper HTTP error status
	// (SSE headers not yet committed, so we can still set status code + JSON body)
	if aegisErr != nil {
		cancel()
		g.sendError(ctx, aegisCtx, config.ErrorConverter, aegisErr)
		return
	}

	// No request type matched - stream is nil. Return error without spawning
	// a drain goroutine (for-range on nil channel blocks forever).
	if stream == nil {
		cancel()
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "streaming is not supported for this request type"))
		return
	}

	// Forward provider response headers stored in context by streaming handlers
	if headers, ok := aegisCtx.Value(schemas.AegisContextKeyProviderResponseHeaders).(map[string]string); ok {
		for key, value := range headers {
			ctx.Response.Header.Set(key, value)
		}
	}

	// Large payload streaming passthrough - bypass SSE event processing, pipe raw upstream
	if g.tryStreamLargeResponse(ctx, aegisCtx) {
		ctx.Response.Header.Set("Cache-Control", "no-cache")
		ctx.Response.Header.Set("Connection", "keep-alive")
		ctx.Response.Header.Set("Access-Control-Allow-Origin", "*")
		cancel()
		go func() {
			for range stream {
			}
		}()
		return
	}

	// Check if streaming is configured for this route
	if config.StreamConfig == nil {
		cancel()
		// Drain the stream channel to prevent goroutine leaks
		go func() {
			for range stream {
			}
		}()
		g.sendError(ctx, aegisCtx, config.ErrorConverter, newAegisError(nil, "streaming is not supported for this integration"))
		return
	}

	// SSE headers set only after successful stream setup - errors above get proper HTTP status codes
	if config.Type == RouteConfigTypeBedrock {
		ctx.SetContentType("application/vnd.amazon.eventstream")
		ctx.Response.Header.Set("x-amzn-bedrock-content-type", "application/json")
	} else {
		ctx.SetContentType("text/event-stream")
	}

	ctx.Response.Header.Set("Cache-Control", "no-cache")
	ctx.Response.Header.Set("Connection", "keep-alive")
	ctx.Response.Header.Set("Access-Control-Allow-Origin", "*")

	// Handle streaming using the centralized approach
	// Pass cancel function so it can be called when the writer exits (errors, completion, etc.)
	g.handleStreaming(ctx, aegisCtx, config, aegisReq, stream, cancel)
}

// handleStreaming processes a stream of AegisResponse objects and sends them as Server-Sent Events (SSE).
// It handles both successful responses and errors in the streaming format.
//
// SSE FORMAT HANDLING:
//
// By default, all responses and errors are sent in the standard SSE format:
//
//	data: {"response": "content"}\n\n
//
// However, some providers (like Anthropic) require custom SSE event formats with explicit event types:
//
//	event: content_block_delta
//	data: {"type": "content_block_delta", "delta": {...}}
//
//	event: message_stop
//	data: {"type": "message_stop"}
//
// STREAMCONFIG CONVERTER BEHAVIOR:
//
// The StreamConfig.ResponseConverter and StreamConfig.ErrorConverter functions can return:
//
// 1. OBJECTS (default behavior):
//   - Return any Go struct/map/interface{}
//   - Will be JSON marshaled and wrapped as: data: {json}\n\n
//   - Example: return map[string]interface{}{"content": "hello"}
//   - Result: data: {"content":"hello"}\n\n
//
// 2. STRINGS (custom SSE format):
//   - Return a complete SSE string with custom event types and formatting
//   - Will be sent directly without any wrapping or modification
//   - Example: return "event: content_block_delta\ndata: {\"type\":\"text\"}\n\n"
//   - Result: event: content_block_delta
//     data: {"type":"text"}
//
// IMPLEMENTATION GUIDELINES:
//
// For standard providers (OpenAI, etc.): Return objects from converters
// For custom SSE providers (Anthropic, etc.): Return pre-formatted SSE strings
//
// When returning strings, ensure they:
// - Include proper event: lines (if needed)
// - Include data: lines with JSON content
// - End with \n\n for proper SSE formatting
// - Follow the provider's specific SSE event specification
//
// CONTEXT CANCELLATION:
//
// The cancel function is called ONLY when client disconnects are detected via write errors.
// Aegis handles cleanup internally for normal completion and errors, so we only cancel
// upstream streams when write errors indicate the client has disconnected.
func (g *GenericRouter) handleStreaming(ctx *fasthttp.RequestCtx, aegisCtx *schemas.AegisContext, config RouteConfig, aegisReq *schemas.AegisRequest, streamChan chan *schemas.AegisStreamChunk, cancel context.CancelFunc) {
	// Signal to tracing middleware that trace completion should be deferred
	// The streaming callback will complete the trace after the stream ends
	ctx.SetUserValue(schemas.AegisContextKeyDeferTraceCompletion, true)

	// Get the trace completer function for use in the streaming callback
	traceCompleter, _ := ctx.UserValue(schemas.AegisContextKeyTraceCompleter).(func())

	// Get stream chunk interceptor for plugin hooks
	interceptor := g.handlerStore.GetStreamChunkInterceptor()
	var httpReq *schemas.HTTPRequest
	if interceptor != nil {
		httpReq = lib.BuildHTTPRequestFromFastHTTP(ctx)
	}

	// Use SSEStreamReader to bypass fasthttp's internal pipe (fasthttputil.PipeConns)
	// which batches multiple SSE events into single TCP segments.
	reader := lib.NewSSEStreamReader()
	ctx.Response.SetBodyStream(reader, -1)

	// Producer goroutine: processes the stream channel, formats events, sends to reader
	go func() {
		defer func() {
			schemas.ReleaseHTTPRequest(httpReq)
			reader.Done()
			// Complete the trace after streaming finishes
			// This ensures all spans (including llm.call) are properly ended before the trace is sent to OTEL
			if traceCompleter != nil {
				traceCompleter()
			}
		}()

		// Create encoder for AWS Event Stream if needed
		var eventStreamEncoder *eventstream.Encoder
		if config.Type == RouteConfigTypeBedrock {
			eventStreamEncoder = eventstream.NewEncoder()
		}

		shouldSendDoneMarker := true
		if config.Type == RouteConfigTypeAnthropic || strings.Contains(config.Path, "/responses") || strings.Contains(config.Path, "/images/generations") {
			shouldSendDoneMarker = false
		}

		// F2: accumulate streamed chat usage/model/text so an agent's streaming
		// run on the compat surfaces feeds the same cost/tokens/judge pipeline as
		// a non-streaming one. Only when the agentic usage hook is wired; the
		// per-chunk cost is a pointer capture + a small append, and the post-loop
		// dispatch is gated to agent VKs inside the hook (no-op otherwise).
		agenticStream := g.agenticUsageHook != nil
		var streamUsage *schemas.AegisLLMUsage
		var streamModel string
		var streamText strings.Builder

		// Process streaming responses
		for chunk := range streamChan {
			if chunk == nil {
				continue
			}

			if agenticStream {
				if cr := chunk.AegisChatResponse; cr != nil {
					if cr.Usage != nil {
						streamUsage = cr.Usage
					}
					if cr.Model != "" {
						streamModel = cr.Model
					}
					for _, dch := range cr.Choices {
						if dch.ChatStreamResponseChoice != nil && dch.ChatStreamResponseChoice.Delta != nil &&
							dch.ChatStreamResponseChoice.Delta.Content != nil {
							streamText.WriteString(*dch.ChatStreamResponseChoice.Delta.Content)
						}
					}
				}
			}

			// Note: We no longer check ctx.Done() here because fasthttp.RequestCtx.Done()
			// only closes when the whole server shuts down, not when an individual client disconnects.
			// Client disconnects are detected via write errors on reader.Send(), which returns false.

			// Handle errors
			if chunk.AegisError != nil {
				var errorResponse interface{}

				// Use stream error converter if available, otherwise fallback to regular error converter
				if config.StreamConfig != nil && config.StreamConfig.ErrorConverter != nil {
					errorResponse = config.StreamConfig.ErrorConverter(aegisCtx, chunk.AegisError)
				} else if config.ErrorConverter != nil {
					errorResponse = config.ErrorConverter(aegisCtx, chunk.AegisError)
				} else {
					// Default error response
					errorResponse = map[string]interface{}{
						"error": map[string]interface{}{
							"type":    "internal_error",
							"message": "An error occurred while processing your request",
						},
					}
				}

				// Check if the error converter returned a raw SSE string or JSON object
				if sseErrorString, ok := errorResponse.(string); ok {
					// CUSTOM SSE FORMAT: The converter returned a complete SSE string
					// This is used by providers like Anthropic that need custom event types
					reader.Send([]byte(sseErrorString))
				} else {
					// STANDARD SSE FORMAT: The converter returned an object
					errorJSON, err := sonic.Marshal(errorResponse)
					if err != nil {
						// Fallback to basic error if marshaling fails
						basicError := map[string]interface{}{
							"error": map[string]interface{}{
								"type":    "internal_error",
								"message": "An error occurred while processing your request",
							},
						}
						if errorJSON, err = sonic.Marshal(basicError); err != nil {
							cancel()
							return
						}
					}

					// Send error as SSE data
					reader.SendEvent("", errorJSON)
				}

				return // End stream on error, Aegis handles cleanup internally
			} else {
				// Allow plugins to modify/filter the chunk via StreamChunkInterceptor
				if interceptor != nil {
					var err error
					chunk, err = interceptor.InterceptChunk(aegisCtx, httpReq, chunk)
					if err != nil {
						if chunk == nil {
							errorJSON, marshalErr := sonic.Marshal(map[string]string{"error": err.Error()})
							if marshalErr != nil {
								cancel()
								return
							}
							// Return error event and stop streaming
							reader.SendError(errorJSON)
							cancel()
							return
						}
						// Else add warn log and continue
						g.logger.Warn("%v", err)
					}
					if chunk == nil {
						// Skip chunk if plugin wants to skip it
						continue
					}
				}
				// Handle successful responses
				// Convert response to integration-specific streaming format
				var eventType string
				var convertedResponse interface{}
				var err error

				switch {
				case chunk.AegisTextCompletionResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.TextStreamResponseConverter(aegisCtx, chunk.AegisTextCompletionResponse)
				case chunk.AegisChatResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.ChatStreamResponseConverter(aegisCtx, chunk.AegisChatResponse)
				case chunk.AegisResponsesStreamResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.ResponsesStreamResponseConverter(aegisCtx, chunk.AegisResponsesStreamResponse)
				case chunk.AegisSpeechStreamResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.SpeechStreamResponseConverter(aegisCtx, chunk.AegisSpeechStreamResponse)
				case chunk.AegisTranscriptionStreamResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.TranscriptionStreamResponseConverter(aegisCtx, chunk.AegisTranscriptionStreamResponse)
				case chunk.AegisImageGenerationStreamResponse != nil:
					eventType, convertedResponse, err = config.StreamConfig.ImageGenerationStreamResponseConverter(aegisCtx, chunk.AegisImageGenerationStreamResponse)
				default:
					requestType := safeGetRequestType(chunk)
					convertedResponse, err = nil, fmt.Errorf("no response converter found for request type: %s", requestType)
				}

				if convertedResponse == nil && err == nil {
					// Skip streaming chunk if no response is available and no error is returned
					continue
				}

				if err != nil {
					// Log conversion error but continue processing
					g.logger.Warn("Failed to convert streaming response: %v", err)
					continue
				}

				// Handle Bedrock Event Stream format
				if config.Type == RouteConfigTypeBedrock && eventStreamEncoder != nil {
					// We need to cast to BedrockStreamEvent to determine event type and structure
					if bedrockEvent, ok := convertedResponse.(*bedrock.BedrockStreamEvent); ok {
						// Convert to sequence of specific Bedrock events
						events := bedrockEvent.ToEncodedEvents()

						// Send all collected events
						for _, evt := range events {
							jsonData, err := sonic.Marshal(evt.Payload)
							if err != nil {
								g.logger.Warn("Failed to marshal bedrock payload: %v", err)
								continue
							}

							headers := eventstream.Headers{
								{
									Name:  ":content-type",
									Value: eventstream.StringValue("application/json"),
								},
								{
									Name:  ":event-type",
									Value: eventstream.StringValue(evt.EventType),
								},
								{
									Name:  ":message-type",
									Value: eventstream.StringValue("event"),
								},
							}

							message := eventstream.Message{
								Headers: headers,
								Payload: jsonData,
							}

							var msgBuf bytes.Buffer
							if err := eventStreamEncoder.Encode(&msgBuf, message); err != nil {
								g.logger.Warn("[Bedrock Stream] Failed to encode message: %v", err)
								cancel()
								return
							}

							if !reader.Send(msgBuf.Bytes()) {
								g.logger.Warn("[Bedrock Stream] Client disconnected")
								cancel()
								return
							}
						}
					}
					// Continue to next chunk (we handled sending internally)
					continue
				}

				// Build and send SSE event
				var buf []byte
				var sent bool
				if sseString, ok := convertedResponse.(string); ok {
					if strings.HasPrefix(sseString, "data: ") || strings.HasPrefix(sseString, "event: ") {
						// Pre-formatted SSE string (e.g. Anthropic custom event types)
						if eventType != "" {
							// Prepend event type line to pre-formatted data
							buf = make([]byte, 0, 7+len(eventType)+1+len(sseString))
							buf = append(buf, "event: "...)
							buf = append(buf, eventType...)
							buf = append(buf, '\n')
							buf = append(buf, sseString...)
							sent = reader.Send(buf)
						} else {
							sent = reader.Send([]byte(sseString))
						}
					} else {
						sent = reader.SendEvent(eventType, []byte(sseString))
					}
				} else {
					responseJSON, err := sonic.Marshal(convertedResponse)
					if err != nil {
						g.logger.Warn("Failed to marshal streaming response: %v", err)
						continue
					}
					sent = reader.SendEvent(eventType, responseJSON)
				}

				if !sent {
					cancel() // Client disconnected, cancel upstream stream
					return
				}
			}
		}

		// Only send the [DONE] marker for plain SSE APIs that expect it.
		// Do NOT send [DONE] for the following cases:
		//   - OpenAI "responses" API and Anthropic messages API: they signal completion by simply closing the stream, not sending [DONE].
		//   - Bedrock: uses AWS Event Stream format rather than SSE with [DONE].
		// Aegis handles any additional cleanup internally on normal stream completion.
		if shouldSendDoneMarker && config.Type != RouteConfigTypeGenAI && config.Type != RouteConfigTypeBedrock {
			if !reader.SendDone() {
				g.logger.Warn("Failed to write SSE done marker: client disconnected")
				cancel()
				return
			}
		}

		// F2: stream finished normally - attribute accumulated usage to the
		// agent's run via the same hook the non-streaming path uses, with a
		// synthesized response carrying the usage/model/text. Off the hot path
		// (body already streamed); gated to agent VKs inside the hook.
		if agenticStream && streamUsage != nil {
			streamContent := streamText.String()
			g.agenticUsageHook(ctx, aegisCtx, aegisReq, &schemas.AegisResponse{
				ChatResponse: &schemas.AegisChatResponse{
					Model: streamModel,
					Usage: streamUsage,
					Choices: []schemas.AegisResponseChoice{{
						ChatNonStreamResponseChoice: &schemas.ChatNonStreamResponseChoice{
							Message: &schemas.ChatMessage{Content: &schemas.ChatMessageContent{ContentStr: &streamContent}},
						},
					}},
					ExtraFields: schemas.AegisResponseExtraFields{ModelRequested: streamModel},
				},
			})
		}
	}()
}

// extractPassthroughModel extracts the model from the passthrough request path and/or body.
// Path patterns: models/{model}, models/{model}:suffix (GenAI), .../models/{model} (Vertex), tunedModels/{model}.
// Body is pre-parsed by parsePassthroughBody to avoid redundant unmarshaling.
func extractPassthroughModel(path string, bodyModel string) string {
	if model := extractModelFromPath(path); model != "" {
		return model
	}
	return bodyModel
}

func extractModelFromPath(path string) string {
	path = strings.TrimPrefix(path, "/")
	parts := strings.Split(path, "/")
	for i, p := range parts {
		if p == "models" || p == "tunedModels" {
			if i+1 < len(parts) {
				model := parts[i+1]
				// Strip :suffix for GenAI (e.g. :generateContent, :streamGenerateContent)
				if idx := strings.Index(model, ":"); idx > 0 {
					model = model[:idx]
				}
				return strings.TrimSpace(model)
			}
			break
		}
	}
	return ""
}

// parsePassthroughBody extracts model and streaming flag from the request body in a
// single unmarshal pass. Pass the raw Content-Type header value so multipart boundaries
// are resolved from the header rather than scraped from the body bytes.
func parsePassthroughBody(contentType string, body []byte) (model string, isStream bool) {
	if len(body) == 0 {
		return
	}
	mediaType, params, err := mime.ParseMediaType(contentType)
	if err == nil && strings.HasPrefix(mediaType, "multipart/") {
		if boundary := params["boundary"]; boundary != "" {
			return parseMultipartPassthroughBody(body, boundary)
		}
	}
	// JSON (or unknown) body - one unmarshal for both fields.
	var parsed struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}
	if err := sonic.Unmarshal(body, &parsed); err == nil {
		model = strings.TrimSpace(parsed.Model)
		isStream = parsed.Stream
	}
	return
}

// parseMultipartPassthroughBody scans multipart parts and extracts model and stream.
//   - Form fields (Content-Disposition name="model"/"stream"): read as plain text.
func parseMultipartPassthroughBody(body []byte, boundary string) (model string, isStream bool) {
	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	for {
		part, err := mr.NextPart()
		if err != nil {
			break
		}
		// Plain form field - check by name.
		switch part.FormName() {
		case "model":
			val, _ := io.ReadAll(part)
			part.Close()
			model = strings.TrimSpace(string(val))
		case "stream":
			val, _ := io.ReadAll(part)
			part.Close()
			s := strings.TrimSpace(strings.ToLower(string(val)))
			isStream = s == "true" || s == "1"
		default:
			part.Close()
		}

		if model != "" && isStream {
			break
		}
	}
	return
}

func (g *GenericRouter) handlePassthrough(ctx *fasthttp.RequestCtx) {
	cfg := g.passthroughCfg

	safeHeaders := make(map[string]string)
	ctx.Request.Header.All()(func(key, value []byte) bool {
		keyStr := strings.ToLower(string(key))
		switch keyStr {
		case "authorization", "api-key", "x-api-key", "x-goog-api-key",
			"host", "connection", "transfer-encoding", "cookie", "set-cookie", "proxy-authorization", "accept-encoding":
		default:
			if strings.HasPrefix(keyStr, "x-bf-") {
				return true // drop internal gateway headers
			}
			safeHeaders[keyStr] = string(value)
		}
		return true
	})

	aegisCtx, cancel := lib.ConvertToAegisContext(ctx, g.handlerStore.ShouldAllowDirectKeys(), g.handlerStore.GetHeaderMatcher())

	path := string(ctx.Path())
	for _, prefix := range g.passthroughCfg.StripPrefix {
		if strings.HasPrefix(path, prefix) {
			path = path[len(prefix):]
			break
		}
	}

	body := ctx.Request.Body()
	// Parse body once to get both model and stream flag.
	contentType := string(ctx.Request.Header.ContentType())
	bodyModel, bodyStream := parsePassthroughBody(contentType, body)
	resolvedModel := extractPassthroughModel(path, bodyModel)
	provider := cfg.Provider
	if cfg.ProviderDetector != nil {
		provider = cfg.ProviderDetector(ctx, resolvedModel)
	}
	provider = getProviderFromHeader(ctx, provider)
	isStreaming := strings.Contains(strings.ToLower(path), "stream") || bodyStream

	passthroughReq := &schemas.AegisPassthroughRequest{
		Method:      string(ctx.Method()),
		Path:        path,
		RawQuery:    string(ctx.URI().QueryString()),
		Body:        body,
		SafeHeaders: safeHeaders,
		Provider:    provider,
		Model:       resolvedModel,
	}

	if isStreaming {
		g.handlePassthroughStream(ctx, aegisCtx, cancel, provider, passthroughReq)
	} else {
		g.handlePassthroughNonStream(ctx, aegisCtx, cancel, provider, passthroughReq)
	}
}

func (g *GenericRouter) handlePassthroughNonStream(
	ctx *fasthttp.RequestCtx,
	aegisCtx *schemas.AegisContext,
	cancel context.CancelFunc,
	provider schemas.ModelProvider,
	req *schemas.AegisPassthroughRequest,
) {
	defer cancel()

	resp, aegisErr := g.client.Passthrough(aegisCtx, provider, req)
	if aegisErr != nil {
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, aegisErr)
		return
	}

	ctx.SetStatusCode(resp.StatusCode)
	for k, v := range resp.Headers {
		switch strings.ToLower(k) {
		case "connection", "transfer-encoding", "set-cookie", "proxy-authenticate", "www-authenticate":
			// drop
		default:
			ctx.Response.Header.Set(k, v)
		}
	}
	ctx.Response.SetBody(resp.Body)
}

func (g *GenericRouter) handlePassthroughStream(
	ctx *fasthttp.RequestCtx,
	aegisCtx *schemas.AegisContext,
	cancel context.CancelFunc,
	provider schemas.ModelProvider,
	req *schemas.AegisPassthroughRequest,
) {
	stream, aegisErr := g.client.PassthroughStream(aegisCtx, provider, req)
	if aegisErr != nil {
		cancel()
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, aegisErr)
		return
	}

	// Read the first chunk to extract status code and headers before streaming begins.
	firstChunk, ok := <-stream
	if !ok {
		cancel()
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, newAegisError(nil, "passthrough stream ended before headers were received"))
		return
	}
	if firstChunk == nil {
		cancel()
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, newAegisError(nil, "passthrough stream returned nil first chunk"))
		return
	}
	if firstChunk.AegisError != nil {
		cancel()
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, firstChunk.AegisError)
		return
	}

	passthroughResp := firstChunk.AegisPassthroughResponse
	if passthroughResp == nil {
		cancel()
		g.sendError(ctx, aegisCtx, func(_ *schemas.AegisContext, err *schemas.AegisError) interface{} {
			return err
		}, newAegisError(nil, "passthrough stream returned empty first chunk"))
		return
	}

	// Skip post-hook body materialization - ctx.Response.Body() would buffer the entire stream.
	ctx.SetUserValue(schemas.AegisContextKeyDeferTraceCompletion, true)

	ctx.SetStatusCode(passthroughResp.StatusCode)
	ctx.SetConnectionClose()
	for k, v := range passthroughResp.Headers {
		switch strings.ToLower(k) {
		case "connection", "transfer-encoding", "content-length", "set-cookie", "proxy-authenticate", "www-authenticate":
			// drop - content-length is invalid for a streaming response
		default:
			ctx.Response.Header.Set(k, v)
		}
	}

	// Use SSEStreamReader to bypass fasthttp's internal pipe batching
	reader := lib.NewSSEStreamReader()
	ctx.Response.SetBodyStream(reader, -1)

	go func() {
		defer func() {
			reader.Done()
			cancel()
		}()

		// Write the first chunk's data.
		if len(passthroughResp.Body) > 0 {
			if !reader.Send(passthroughResp.Body) {
				cancel()
				return
			}
		}

		for chunk := range stream {
			if chunk == nil {
				continue
			}
			if chunk.AegisError != nil {
				break
			}
			if chunk.AegisPassthroughResponse != nil && len(chunk.AegisPassthroughResponse.Body) > 0 {
				if !reader.Send(chunk.AegisPassthroughResponse.Body) {
					cancel()
					return
				}
			}
		}
	}()
}
