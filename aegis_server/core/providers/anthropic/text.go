package anthropic

import (
	"fmt"
	"strings"

	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAnthropicTextCompletionRequest converts a Aegis text completion request to Anthropic format
func ToAnthropicTextCompletionRequest(aegisReq *schemas.AegisTextCompletionRequest) *AnthropicTextRequest {
	if aegisReq == nil {
		return nil
	}

	prompt := ""
	if aegisReq.Input.PromptStr != nil {
		prompt = *aegisReq.Input.PromptStr
	} else if len(aegisReq.Input.PromptArray) > 0 {
		prompt = strings.Join(aegisReq.Input.PromptArray, "\n\n")
	}

	anthropicReq := &AnthropicTextRequest{
		Model:             aegisReq.Model,
		Prompt:            fmt.Sprintf("\n\nHuman: %s\n\nAssistant:", prompt),
		MaxTokensToSample: AnthropicDefaultMaxTokens, // Default value
	}

	// Convert parameters
	if aegisReq.Params != nil {
		if aegisReq.Params.MaxTokens != nil {
			anthropicReq.MaxTokensToSample = *aegisReq.Params.MaxTokens
		}
		anthropicReq.Temperature = aegisReq.Params.Temperature
		anthropicReq.TopP = aegisReq.Params.TopP
		anthropicReq.StopSequences = aegisReq.Params.Stop

		if aegisReq.Params.ExtraParams != nil {
			anthropicReq.ExtraParams = aegisReq.Params.ExtraParams
			if topK, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["top_k"]); ok {
				delete(anthropicReq.ExtraParams, "top_k")
				anthropicReq.TopK = topK
			}
		}
	}

	return anthropicReq
}

// ToAegisTextCompletionRequest converts an Anthropic text request back to Aegis format
func (req *AnthropicTextRequest) ToAegisTextCompletionRequest(ctx *schemas.AegisContext) *schemas.AegisTextCompletionRequest {
	if req == nil {
		return nil
	}

	provider, model := schemas.ParseModelString(req.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.Anthropic))

	aegisReq := &schemas.AegisTextCompletionRequest{
		Provider: provider,
		Model:    model,
		Input: &schemas.TextCompletionInput{
			PromptStr: &req.Prompt,
		},
		Params: &schemas.TextCompletionParameters{
			MaxTokens:   &req.MaxTokensToSample,
			Temperature: req.Temperature,
			TopP:        req.TopP,
			Stop:        req.StopSequences,
		},
		Fallbacks: schemas.ParseFallbacks(req.Fallbacks),
	}

	// Add extra params if present
	if req.TopK != nil {
		aegisReq.Params.ExtraParams = map[string]interface{}{
			"top_k": *req.TopK,
		}
	}

	return aegisReq
}

// ToAegisTextCompletionResponse converts an Anthropic text response back to Aegis format
func (response *AnthropicTextResponse) ToAegisTextCompletionResponse() *schemas.AegisTextCompletionResponse {
	if response == nil {
		return nil
	}
	return &schemas.AegisTextCompletionResponse{
		ID:     response.ID,
		Object: "text_completion",
		Choices: []schemas.AegisResponseChoice{
			{
				Index: 0,
				TextCompletionResponseChoice: &schemas.TextCompletionResponseChoice{
					Text: &response.Completion,
				},
			},
		},
		Usage: &schemas.AegisLLMUsage{
			PromptTokens:     response.Usage.InputTokens,
			CompletionTokens: response.Usage.OutputTokens,
			TotalTokens:      response.Usage.InputTokens + response.Usage.OutputTokens,
		},
		Model: response.Model,
		ExtraFields: schemas.AegisResponseExtraFields{
			RequestType: schemas.TextCompletionRequest,
			Provider:    schemas.Anthropic,
		},
	}
}

// ToAnthropicTextCompletionResponse converts a AegisResponse back to Anthropic text completion format
func ToAnthropicTextCompletionResponse(aegisResp *schemas.AegisTextCompletionResponse) *AnthropicTextResponse {
	if aegisResp == nil {
		return nil
	}

	anthropicResp := &AnthropicTextResponse{
		ID:    aegisResp.ID,
		Type:  "completion",
		Model: aegisResp.Model,
	}

	// Convert choices to completion text
	if len(aegisResp.Choices) > 0 {
		choice := aegisResp.Choices[0] // Anthropic text API typically returns one choice

		if choice.TextCompletionResponseChoice != nil && choice.TextCompletionResponseChoice.Text != nil {
			anthropicResp.Completion = *choice.TextCompletionResponseChoice.Text
		}
	}

	// Convert usage information
	if aegisResp.Usage != nil {
		anthropicResp.Usage.InputTokens = aegisResp.Usage.PromptTokens
		anthropicResp.Usage.OutputTokens = aegisResp.Usage.CompletionTokens
	}

	return anthropicResp
}
