package bedrock

import (
	"net/http"

	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

func parseBedrockHTTPError(statusCode int, headers http.Header, body []byte) *schemas.AegisError {
	fastResp := fasthttp.AcquireResponse()
	defer fasthttp.ReleaseResponse(fastResp)

	fastResp.SetStatusCode(statusCode)
	for k, values := range headers {
		for _, value := range values {
			fastResp.Header.Add(k, value)
		}
	}
	fastResp.SetBody(body)

	var errorResp BedrockError
	aegisErr := providerUtils.HandleProviderAPIError(fastResp, &errorResp)
	if errorResp.Message != "" {
		if aegisErr.Error == nil {
			aegisErr.Error = &schemas.ErrorField{}
		}
		aegisErr.Error.Message = errorResp.Message
		aegisErr.Error.Code = errorResp.Code
	}

	return aegisErr
}
