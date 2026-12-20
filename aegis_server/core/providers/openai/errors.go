package openai

import (
	"fmt"
	"strings"

	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

// ErrorConverter is a function that converts provider-specific error responses to AegisError.
type ErrorConverter func(resp *fasthttp.Response, requestType schemas.RequestType, providerName schemas.ModelProvider, model string) *schemas.AegisError

// ParseOpenAIError parses OpenAI error responses.
func ParseOpenAIError(resp *fasthttp.Response, requestType schemas.RequestType, providerName schemas.ModelProvider, model string) *schemas.AegisError {
	var errorResp schemas.AegisError

	aegisErr := providerUtils.HandleProviderAPIError(resp, &errorResp)

	if errorResp.EventID != nil {
		aegisErr.EventID = errorResp.EventID
	}

	if errorResp.Error != nil {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Type = errorResp.Error.Type
		aegisErr.Error.Code = errorResp.Error.Code
		if errorResp.Error.Message != "" {
			aegisErr.Error.Message = errorResp.Error.Message
		}
		aegisErr.Error.Param = errorResp.Error.Param
		if errorResp.Error.EventID != nil {
			aegisErr.Error.EventID = errorResp.Error.EventID
		}
	}

	if aegisErr.Error == nil {
		aegisErr.Error = &schemas.ErrorField{}
	}
	if strings.TrimSpace(aegisErr.Error.Message) == "" {
		if aegisErr.StatusCode != nil {
			aegisErr.Error.Message = fmt.Sprintf("provider API error (status %d)", *aegisErr.StatusCode)
		} else {
			aegisErr.Error.Message = "provider API error"
		}
	}

	// Set ExtraFields unconditionally so provider/model/request metadata is always attached
	if aegisErr != nil {
		aegisErr.ExtraFields.Provider = providerName
		aegisErr.ExtraFields.ModelRequested = model
		aegisErr.ExtraFields.RequestType = requestType
	}

	return aegisErr
}
