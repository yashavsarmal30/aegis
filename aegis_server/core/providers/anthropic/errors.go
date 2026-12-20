package anthropic

import (
	"fmt"

	"github.com/bytedance/sonic"
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	schemas "github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

// ToAnthropicChatCompletionError converts a AegisError to AnthropicMessageError
func ToAnthropicChatCompletionError(aegisErr *schemas.AegisError) *AnthropicMessageError {
	if aegisErr == nil {
		return nil
	}

	// Safely extract type and message from nested error
	errorType := "api_error"
	message := ""
	if aegisErr.Error != nil {
		if aegisErr.Error.Type != nil && *aegisErr.Error.Type != "" {
			errorType = *aegisErr.Error.Type
		}
		message = aegisErr.Error.Message
	}

	// Handle nested error fields with nil checks
	errorStruct := AnthropicMessageErrorStruct{
		Type:    errorType,
		Message: message,
	}

	return &AnthropicMessageError{
		Type:  "error", // always "error" for Anthropic
		Error: errorStruct,
	}
}

// ToAnthropicResponsesStreamError converts a AegisError to Anthropic responses streaming error in SSE format
func ToAnthropicResponsesStreamError(aegisErr *schemas.AegisError) string {
	if aegisErr == nil {
		return ""
	}

	anthropicErr := ToAnthropicChatCompletionError(aegisErr)

	// Marshal to JSON
	jsonData, err := sonic.Marshal(anthropicErr)
	if err != nil {
		return ""
	}

	// Format as Anthropic SSE error event
	return fmt.Sprintf("event: error\ndata: %s\n\n", jsonData)
}

func parseAnthropicError(resp *fasthttp.Response, meta *providerUtils.RequestMetadata) *schemas.AegisError {
	var errorResp AnthropicError
	aegisErr := providerUtils.HandleProviderAPIError(resp, &errorResp)
	if errorResp.Error != nil {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Type = &errorResp.Error.Type
		aegisErr.Error.Message = errorResp.Error.Message
	}
	if meta != nil {
		aegisErr.ExtraFields.Provider = meta.Provider
		aegisErr.ExtraFields.ModelRequested = meta.Model
		aegisErr.ExtraFields.RequestType = meta.RequestType
	}
	return aegisErr
}
