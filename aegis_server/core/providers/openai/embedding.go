package openai

import (
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAegisEmbeddingRequest converts an OpenAI embedding request to Aegis format
func (request *OpenAIEmbeddingRequest) ToAegisEmbeddingRequest(ctx *schemas.AegisContext) *schemas.AegisEmbeddingRequest {
	provider, model := schemas.ParseModelString(request.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.OpenAI))

	return &schemas.AegisEmbeddingRequest{
		Provider:  provider,
		Model:     model,
		Input:     request.Input,
		Params:    &request.EmbeddingParameters,
		Fallbacks: schemas.ParseFallbacks(request.Fallbacks),
	}
}

// ToOpenAIEmbeddingRequest converts a Aegis embedding request to OpenAI format
func ToOpenAIEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) *OpenAIEmbeddingRequest {
	if aegisReq == nil {
		return nil
	}

	params := aegisReq.Params

	openaiReq := &OpenAIEmbeddingRequest{
		Model: aegisReq.Model,
		Input: aegisReq.Input,
	}

	// Map parameters
	if params != nil {
		openaiReq.EmbeddingParameters = *params
	}

	if aegisReq.Params != nil {
		openaiReq.ExtraParams = aegisReq.Params.ExtraParams
	}
	return openaiReq
}
