package xai

import (
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

// XAIErrorResponse represents xAI's error response format
type XAIErrorResponse struct {
	Code  string `json:"code"`
	Error string `json:"error"`
}

// ParseXAIError parses xAI-specific error responses.
// xAI returns errors in format: {"code": "...", "error": "..."}
// Unlike OpenAI which uses: {"error": {"message": "...", "type": "...", "code": "..."}}
func ParseXAIError(resp *fasthttp.Response, requestType schemas.RequestType, providerName schemas.ModelProvider, model string) *schemas.AegisError {
	// Try to parse xAI error format
	var xaiErr XAIErrorResponse
	aegisErr := providerUtils.HandleProviderAPIError(resp, &xaiErr)

	if aegisErr == nil {
		return nil
	}

	// If we successfully parsed xAI format, extract the fields
	if xaiErr.Error != "" {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Message = xaiErr.Error
		if xaiErr.Code != "" {
			aegisErr.Error.Code = schemas.Ptr(xaiErr.Code)
		}
	}

	// Set ExtraFields individually to preserve RawResponse from HandleProviderAPIError
	aegisErr.ExtraFields.Provider = providerName
	aegisErr.ExtraFields.ModelRequested = model
	aegisErr.ExtraFields.RequestType = requestType

	return aegisErr
}
