package bedrock

import (
	"strings"

	"github.com/aegis-ai/ai-security/core/providers/anthropic"
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToBedrockTextCompletionRequest converts a Aegis text completion request to Bedrock format
func ToBedrockTextCompletionRequest(aegisReq *schemas.AegisTextCompletionRequest) *BedrockTextCompletionRequest {
	if aegisReq == nil || (aegisReq.Input.PromptStr == nil && len(aegisReq.Input.PromptArray) == 0) {
		return nil
	}

	// Extract the raw prompt from aegisReq
	prompt := ""
	if aegisReq.Input != nil {
		if aegisReq.Input.PromptStr != nil {
			prompt = *aegisReq.Input.PromptStr
		} else if len(aegisReq.Input.PromptArray) > 0 && aegisReq.Input.PromptArray != nil {
			prompt = strings.Join(aegisReq.Input.PromptArray, "\n\n")
		}
	}

	bedrockReq := &BedrockTextCompletionRequest{
		Prompt: prompt,
	}

	// Apply parameters
	if aegisReq.Params != nil {
		bedrockReq.Temperature = aegisReq.Params.Temperature
		bedrockReq.TopP = aegisReq.Params.TopP

		if aegisReq.Params.ExtraParams != nil {
			bedrockReq.ExtraParams = aegisReq.Params.ExtraParams
			if topK, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["top_k"]); ok {
				delete(bedrockReq.ExtraParams, "top_k")
				bedrockReq.TopK = topK
			}
		}
	}

	// Apply model-specific formatting and field naming
	if strings.Contains(aegisReq.Model, "anthropic.") || strings.Contains(aegisReq.Model, "claude") {
		// For Claude models, wrap the prompt in Anthropic format and use Anthropic field names
		anthropicReq := anthropic.ToAnthropicTextCompletionRequest(aegisReq)
		bedrockReq.Prompt = anthropicReq.Prompt
		bedrockReq.MaxTokensToSample = &anthropicReq.MaxTokensToSample
		bedrockReq.StopSequences = anthropicReq.StopSequences
	} else {
		// For other models, use standard field names with raw prompt
		if aegisReq.Params != nil {
			bedrockReq.MaxTokens = aegisReq.Params.MaxTokens
			bedrockReq.Stop = aegisReq.Params.Stop
		}
	}

	return bedrockReq
}

// ToAegisTextCompletionRequest converts a Bedrock text completion request to Aegis format
func (request *BedrockTextCompletionRequest) ToAegisTextCompletionRequest(ctx *schemas.AegisContext) *schemas.AegisTextCompletionRequest {
	if request == nil {
		return nil
	}

	prompt := request.Prompt
	// Fallback for Claude 3 Messages API
	if prompt == "" && len(request.Messages) > 0 {
		var parts []string
		for _, msg := range request.Messages {
			for _, content := range msg.Content {
				if content.Text != nil {
					parts = append(parts, *content.Text)
				}
			}
		}
		prompt = strings.Join(parts, "\n\n")
	}

	provider, model := schemas.ParseModelString(request.ModelID, utils.CheckAndSetDefaultProvider(ctx, schemas.Bedrock))

	aegisReq := &schemas.AegisTextCompletionRequest{
		Provider: provider,
		Model:    model,
		Input: &schemas.TextCompletionInput{
			PromptStr: &prompt,
		},
		Params: &schemas.TextCompletionParameters{
			Temperature: request.Temperature,
			TopP:        request.TopP,
		},
	}

	if request.MaxTokens != nil {
		aegisReq.Params.MaxTokens = request.MaxTokens
	} else if request.MaxTokensToSample != nil {
		aegisReq.Params.MaxTokens = request.MaxTokensToSample
	}

	if len(request.Stop) > 0 {
		aegisReq.Params.Stop = request.Stop
	} else if len(request.StopSequences) > 0 {
		aegisReq.Params.Stop = request.StopSequences
	}

	return aegisReq
}

// ToAegisTextCompletionResponse converts a Bedrock Anthropic text response to Aegis format
func (response *BedrockAnthropicTextResponse) ToAegisTextCompletionResponse() *schemas.AegisTextCompletionResponse {
	if response == nil {
		return nil
	}

	return &schemas.AegisTextCompletionResponse{
		Object: "text_completion",
		Choices: []schemas.AegisResponseChoice{
			{
				Index: 0,
				TextCompletionResponseChoice: &schemas.TextCompletionResponseChoice{
					Text: &response.Completion,
				},
				FinishReason: &response.StopReason,
			},
		},
		ExtraFields: schemas.AegisResponseExtraFields{
			RequestType: schemas.TextCompletionRequest,
			Provider:    schemas.Bedrock,
		},
	}
}

// ToAegisTextCompletionResponse converts a Bedrock Mistral text response to Aegis format
func (response *BedrockMistralTextResponse) ToAegisTextCompletionResponse() *schemas.AegisTextCompletionResponse {
	if response == nil {
		return nil
	}

	var choices []schemas.AegisResponseChoice
	for i, output := range response.Outputs {
		choices = append(choices, schemas.AegisResponseChoice{
			Index: i,
			TextCompletionResponseChoice: &schemas.TextCompletionResponseChoice{
				Text: &output.Text,
			},
			FinishReason: &output.StopReason,
		})
	}

	return &schemas.AegisTextCompletionResponse{
		Object:  "text_completion",
		Choices: choices,
		ExtraFields: schemas.AegisResponseExtraFields{
			RequestType: schemas.TextCompletionRequest,
			Provider:    schemas.Bedrock,
		},
	}
}

// ToBedrockTextCompletionResponse converts a AegisTextCompletionResponse back to Bedrock text completion format
// Returns either *BedrockAnthropicTextResponse or *BedrockMistralTextResponse based on the model
func ToBedrockTextCompletionResponse(aegisResp *schemas.AegisTextCompletionResponse) interface{} {
	if aegisResp == nil {
		return nil
	}

	// Determine response format based on model
	// Use ModelRequested from ExtraFields if available, otherwise use Model
	model := aegisResp.Model
	if aegisResp.ExtraFields.ModelRequested != "" {
		model = aegisResp.ExtraFields.ModelRequested
	}

	if strings.Contains(model, "anthropic.") || strings.Contains(model, "claude") {
		// Convert to Anthropic format
		bedrockResp := &BedrockAnthropicTextResponse{}

		// Convert choices to completion text
		if len(aegisResp.Choices) > 0 {
			choice := aegisResp.Choices[0] // Anthropic text API typically returns one choice
			if choice.TextCompletionResponseChoice != nil && choice.TextCompletionResponseChoice.Text != nil {
				bedrockResp.Completion = *choice.TextCompletionResponseChoice.Text
			}
			if choice.FinishReason != nil {
				bedrockResp.StopReason = *choice.FinishReason
			}
		}

		return bedrockResp
	} else if strings.Contains(model, "mistral.") {
		// Convert to Mistral format
		bedrockResp := &BedrockMistralTextResponse{}

		// Convert choices to outputs
		for _, choice := range aegisResp.Choices {
			var output struct {
				Text       string `json:"text"`
				StopReason string `json:"stop_reason"`
			}

			if choice.TextCompletionResponseChoice != nil && choice.TextCompletionResponseChoice.Text != nil {
				output.Text = *choice.TextCompletionResponseChoice.Text
			}
			if choice.FinishReason != nil {
				output.StopReason = *choice.FinishReason
			}

			bedrockResp.Outputs = append(bedrockResp.Outputs, output)
		}

		return bedrockResp
	}

	// Default to Anthropic format if model type cannot be determined
	bedrockResp := &BedrockAnthropicTextResponse{}
	if len(aegisResp.Choices) > 0 {
		choice := aegisResp.Choices[0]
		if choice.TextCompletionResponseChoice != nil && choice.TextCompletionResponseChoice.Text != nil {
			bedrockResp.Completion = *choice.TextCompletionResponseChoice.Text
		}
		if choice.FinishReason != nil {
			bedrockResp.StopReason = *choice.FinishReason
		}
	}

	return bedrockResp
}
