package vllm

import (
	"github.com/bytedance/sonic"
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	schemas "github.com/aegis-ai/ai-security/core/schemas"
)

func HandleVLLMResponse[T any](responseBody []byte, response *T, requestBody []byte, sendBackRawRequest bool, sendBackRawResponse bool) (rawRequest interface{}, rawResponse interface{}, aegisErr *schemas.AegisError) {
	var errorResp schemas.AegisError
	rawRequest, rawResponse, aegisErr = providerUtils.HandleProviderResponse(responseBody, response, requestBody, sendBackRawRequest, sendBackRawResponse)
	if aegisErr != nil {
		return rawRequest, rawResponse, aegisErr
	}
	if err := sonic.Unmarshal(responseBody, &errorResp); err == nil && errorResp.Error != nil && errorResp.Error.Message != "" {
		errorResp.ExtraFields = schemas.AegisErrorExtraFields{
			Provider: schemas.VLLM,
		}
		return rawRequest, rawResponse, &errorResp
	}
	return rawRequest, rawResponse, nil
}
