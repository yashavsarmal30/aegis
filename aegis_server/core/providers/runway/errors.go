package runway

import (
	"strings"

	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	schemas "github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

// parseRunwayError parses Runway API error responses and converts them to AegisError.
func parseRunwayError(resp *fasthttp.Response, meta *providerUtils.RequestMetadata) *schemas.AegisError {
	// Parse as RunwayAPIError
	var errorResp RunwayAPIError
	aegisErr := providerUtils.HandleProviderAPIError(resp, &errorResp)

	// Set error message if available
	if errorResp.Error != "" {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Message = errorResp.Error
	} else if aegisErr.Error != nil && aegisErr.Error.Message == "" {
		// If no error message was extracted, use a generic one
		aegisErr.Error.Message = "Runway API request failed"
	} else if aegisErr.Error == nil {
		aegisErr.Error = &schemas.ErrorField{
			Message: "Runway API request failed",
		}
	}

	// Remove trailing newlines
	if aegisErr.Error != nil && aegisErr.Error.Message != "" {
		aegisErr.Error.Message = strings.TrimRight(aegisErr.Error.Message, "\n")
	}

	// Set metadata
	if meta != nil {
		aegisErr.ExtraFields.Provider = meta.Provider
		aegisErr.ExtraFields.ModelRequested = meta.Model
		aegisErr.ExtraFields.RequestType = meta.RequestType
	}

	return aegisErr
}
