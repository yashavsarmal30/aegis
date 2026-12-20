package openai

import (
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAegisSpeechRequest converts an OpenAI speech request to Aegis format
func (request *OpenAISpeechRequest) ToAegisSpeechRequest(ctx *schemas.AegisContext) *schemas.AegisSpeechRequest {
	provider, model := schemas.ParseModelString(request.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.OpenAI))

	return &schemas.AegisSpeechRequest{
		Provider:  provider,
		Model:     model,
		Input:     &schemas.SpeechInput{Input: request.Input},
		Params:    &request.SpeechParameters,
		Fallbacks: schemas.ParseFallbacks(request.Fallbacks),
	}
}

// ToOpenAISpeechRequest converts a Aegis speech request to OpenAI format
func ToOpenAISpeechRequest(aegisReq *schemas.AegisSpeechRequest) *OpenAISpeechRequest {
	if aegisReq == nil || aegisReq.Input.Input == "" {
		return nil
	}

	speechInput := aegisReq.Input
	params := aegisReq.Params

	openaiReq := &OpenAISpeechRequest{
		Model: aegisReq.Model,
		Input: speechInput.Input,
	}

	if params != nil {
		openaiReq.SpeechParameters = *params
	}

	if aegisReq.Params != nil {
		openaiReq.ExtraParams = aegisReq.Params.ExtraParams
	}
	return openaiReq
}
