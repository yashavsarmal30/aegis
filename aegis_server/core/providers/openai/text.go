package openai

import (
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToOpenAITextCompletionRequest converts a Aegis text completion request to OpenAI format
func ToOpenAITextCompletionRequest(aegisReq *schemas.AegisTextCompletionRequest) *OpenAITextCompletionRequest {
	if aegisReq == nil {
		return nil
	}
	params := aegisReq.Params
	openaiReq := &OpenAITextCompletionRequest{
		Model:  aegisReq.Model,
		Prompt: aegisReq.Input,
	}
	if params != nil {
		openaiReq.TextCompletionParameters = *params
		// Drop user field if it exceeds OpenAI's 64 character limit
		openaiReq.TextCompletionParameters.User = SanitizeUserField(openaiReq.TextCompletionParameters.User)
	}
	if aegisReq.Params != nil {
		openaiReq.ExtraParams = aegisReq.Params.ExtraParams
	}
	return openaiReq
}

// ToAegisTextCompletionRequest converts an OpenAI text completion request to Aegis format
func (req *OpenAITextCompletionRequest) ToAegisTextCompletionRequest(ctx *schemas.AegisContext) *schemas.AegisTextCompletionRequest {
	if req == nil {
		return nil
	}

	provider, model := schemas.ParseModelString(req.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.OpenAI))

	return &schemas.AegisTextCompletionRequest{
		Provider:  provider,
		Model:     model,
		Input:     req.Prompt,
		Params:    &req.TextCompletionParameters,
		Fallbacks: schemas.ParseFallbacks(req.Fallbacks),
	}
}
