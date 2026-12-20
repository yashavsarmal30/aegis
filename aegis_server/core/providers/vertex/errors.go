package vertex

import (
	"errors"
	"strings"

	"github.com/bytedance/sonic"
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/valyala/fasthttp"
)

func parseVertexError(resp *fasthttp.Response, meta *providerUtils.RequestMetadata) *schemas.AegisError {
	var providerName schemas.ModelProvider
	if meta != nil {
		providerName = meta.Provider
	}

	var openAIErr schemas.AegisError
	var vertexErr []VertexError

	decodedBody, err := providerUtils.CheckAndDecodeBody(resp)
	if err != nil {
		aegisErr := providerUtils.NewAegisOperationError(schemas.ErrProviderResponseDecode, err, providerName)
		if meta != nil {
			aegisErr.ExtraFields = schemas.AegisErrorExtraFields{
				Provider:       meta.Provider,
				ModelRequested: meta.Model,
				RequestType:    meta.RequestType,
			}
		}
		return aegisErr
	}

	// Check for empty response
	trimmed := strings.TrimSpace(string(decodedBody))
	if len(trimmed) == 0 {
		aegisErr := &schemas.AegisError{
			IsAegisError: false,
			StatusCode:     schemas.Ptr(resp.StatusCode()),
			Error: &schemas.ErrorField{
				Message: schemas.ErrProviderResponseEmpty,
			},
		}
		if meta != nil {
			aegisErr.ExtraFields = schemas.AegisErrorExtraFields{
				Provider:       meta.Provider,
				ModelRequested: meta.Model,
				RequestType:    meta.RequestType,
			}
		}
		return aegisErr
	}

	// Check for HTML error response before attempting JSON parsing
	if providerUtils.IsHTMLResponse(resp, decodedBody) {
		aegisErr := &schemas.AegisError{
			IsAegisError: false,
			StatusCode:     schemas.Ptr(resp.StatusCode()),
			Error: &schemas.ErrorField{
				Message: schemas.ErrProviderResponseHTML,
				Error:   errors.New(string(decodedBody)),
			},
		}
		if meta != nil {
			aegisErr.ExtraFields = schemas.AegisErrorExtraFields{
				Provider:       meta.Provider,
				ModelRequested: meta.Model,
				RequestType:    meta.RequestType,
			}
		}
		return aegisErr
	}

	createError := func(message string) *schemas.AegisError {
		aegisErr := providerUtils.NewProviderAPIError(message, nil, resp.StatusCode(), providerName, nil, nil)
		if meta != nil {
			aegisErr.ExtraFields = schemas.AegisErrorExtraFields{
				Provider:       meta.Provider,
				ModelRequested: meta.Model,
				RequestType:    meta.RequestType,
			}
		}
		return aegisErr
	}

	if err := sonic.Unmarshal(decodedBody, &openAIErr); err != nil || openAIErr.Error == nil {
		// Try Vertex error format if OpenAI format fails or is incomplete
		if err := sonic.Unmarshal(decodedBody, &vertexErr); err != nil {
			//try with single Vertex error format
			var vertexErr VertexError
			if err := sonic.Unmarshal(decodedBody, &vertexErr); err != nil {
				// Try VertexValidationError format (validation errors from Mistral endpoint)
				var validationErr VertexValidationError
				if err := sonic.Unmarshal(decodedBody, &validationErr); err != nil {
					aegisErr := providerUtils.NewAegisOperationError(schemas.ErrProviderResponseUnmarshal, err, providerName)
					if meta != nil {
						aegisErr.ExtraFields = schemas.AegisErrorExtraFields{
							Provider:       meta.Provider,
							ModelRequested: meta.Model,
							RequestType:    meta.RequestType,
						}
					}
					return aegisErr
				}
				if len(validationErr.Detail) > 0 {
					return createError(validationErr.Detail[0].Msg)
				}
				return createError("Unknown error")
			}
			return createError(vertexErr.Error.Message)
		}
		if len(vertexErr) > 0 {
			return createError(vertexErr[0].Error.Message)
		}
		return createError("Unknown error")
	}
	// OpenAI error format succeeded with valid Error field
	return createError(openAIErr.Error.Message)
}
