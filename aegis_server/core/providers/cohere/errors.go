package cohere

import (
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

func parseCohereError(resp *fasthttp.Response, meta *providerUtils.RequestMetadata) *schemas.AegisError {
	var errorResp CohereError
	aegisErr := providerUtils.HandleProviderAPIError(resp, &errorResp)
	aegisErr.Type = &errorResp.Type
	if aegisErr.Error == nil {
		aegisErr.Error = &schemas.ErrorField{}
	}
	aegisErr.Error.Message = errorResp.Message
	if errorResp.Code != nil {
		aegisErr.Error.Code = errorResp.Code
	}
	if meta != nil {
		aegisErr.ExtraFields.Provider = meta.Provider
		aegisErr.ExtraFields.ModelRequested = meta.Model
		aegisErr.ExtraFields.RequestType = meta.RequestType
	}
	return aegisErr
}
