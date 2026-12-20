package anthropic

import (
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAegisCountTokensResponse converts an Anthropic count tokens response to Aegis format
func (resp *AnthropicCountTokensResponse) ToAegisCountTokensResponse(model string) *schemas.AegisCountTokensResponse {
	if resp == nil {
		return nil
	}

	totalTokens := resp.InputTokens

	aegisResp := &schemas.AegisCountTokensResponse{
		Model:       model,
		InputTokens: resp.InputTokens,
		TotalTokens: &totalTokens,
		Object:      "response.input_tokens",
	}

	return aegisResp
}

// ToAnthropicCountTokensResponse converts a Aegis count tokens response to Anthropic format.
func ToAnthropicCountTokensResponse(aegisResp *schemas.AegisCountTokensResponse) *AnthropicCountTokensResponse {
	if aegisResp == nil {
		return nil
	}

	return &AnthropicCountTokensResponse{
		InputTokens: aegisResp.InputTokens,
	}
}
