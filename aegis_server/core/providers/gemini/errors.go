package gemini

import (
	"strconv"
	"strings"

	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

// ToGeminiError derives a GeminiGenerationError from a AegisError
func ToGeminiError(aegisErr *schemas.AegisError) *GeminiGenerationError {
	if aegisErr == nil {
		return nil
	}
	code := 500
	status := ""
	if aegisErr.Error != nil && aegisErr.Error.Type != nil {
		status = *aegisErr.Error.Type
	}
	message := ""
	if aegisErr.Error != nil && aegisErr.Error.Message != "" {
		message = aegisErr.Error.Message
	}
	if aegisErr.StatusCode != nil {
		code = *aegisErr.StatusCode
	}
	return &GeminiGenerationError{
		Error: &GeminiGenerationErrorStruct{
			Code:    code,
			Message: message,
			Status:  status,
		},
	}
}

// parseGeminiError parses Gemini error responses
func parseGeminiError(resp *fasthttp.Response, meta *providerUtils.RequestMetadata) *schemas.AegisError {
	// Try to parse as []GeminiGenerationError
	var errorResps []GeminiGenerationError
	aegisErr := providerUtils.HandleProviderAPIError(resp, &errorResps)
	if len(errorResps) > 0 {
		var message string
		var firstError *GeminiGenerationErrorStruct
		for _, errorResp := range errorResps {
			if errorResp.Error != nil {
				if firstError == nil {
					firstError = errorResp.Error
				}
				message = message + errorResp.Error.Message + "\n"
			}
		}
		// Trim trailing newline
		message = strings.TrimSuffix(message, "\n")
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		// Set Code from first error if available
		if firstError != nil {
			aegisErr.Error.Code = schemas.Ptr(strconv.Itoa(firstError.Code))
		}
		// Set Message to trimmed concatenated message
		aegisErr.Error.Message = message
		if meta != nil {
			aegisErr.ExtraFields.Provider = meta.Provider
			aegisErr.ExtraFields.ModelRequested = meta.Model
			aegisErr.ExtraFields.RequestType = meta.RequestType
		}
		return aegisErr
	}

	// Try to parse as GeminiGenerationError
	var errorResp GeminiGenerationError
	aegisErr = providerUtils.HandleProviderAPIError(resp, &errorResp)
	if errorResp.Error != nil {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Code = schemas.Ptr(strconv.Itoa(errorResp.Error.Code))
		aegisErr.Error.Message = errorResp.Error.Message
	}
	if meta != nil {
		aegisErr.ExtraFields.Provider = meta.Provider
		aegisErr.ExtraFields.ModelRequested = meta.Model
		aegisErr.ExtraFields.RequestType = meta.RequestType
	}
	return aegisErr
}
