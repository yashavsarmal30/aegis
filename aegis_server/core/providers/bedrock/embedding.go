package bedrock

import (
	"fmt"
	"strings"

	"github.com/aegis-ai/ai-security/core/providers/cohere"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToBedrockTitanEmbeddingRequest converts a Aegis embedding request to Bedrock Titan format
func ToBedrockTitanEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) (*BedrockTitanEmbeddingRequest, error) {
	if aegisReq == nil {
		return nil, fmt.Errorf("aegis embedding request is nil")
	}

	// Validate that only single text input is provided for Titan models
	if aegisReq.Input.Text == nil && len(aegisReq.Input.Texts) == 0 {
		return nil, fmt.Errorf("no input text provided for embedding")
	}

	// Validate dimensions parameter - Titan models do not support it
	if aegisReq.Params != nil && aegisReq.Params.Dimensions != nil {
		return nil, fmt.Errorf("amazon Titan embedding models do not support custom dimensions parameter")
	}

	titanReq := &BedrockTitanEmbeddingRequest{}

	// Set input text
	if aegisReq.Input.Text != nil {
		titanReq.InputText = *aegisReq.Input.Text
	} else if len(aegisReq.Input.Texts) > 0 {
		var embeddingText string
		for _, text := range aegisReq.Input.Texts {
			embeddingText += text + " \n"
		}
		titanReq.InputText = embeddingText
	}
	if aegisReq.Params != nil {
		titanReq.ExtraParams = aegisReq.Params.ExtraParams
	}

	return titanReq, nil
}

// ToAegisEmbeddingResponse converts a Bedrock Titan embedding response to Aegis format
func (response *BedrockTitanEmbeddingResponse) ToAegisEmbeddingResponse() *schemas.AegisEmbeddingResponse {
	if response == nil {
		return nil
	}

	aegisResponse := &schemas.AegisEmbeddingResponse{
		Object: "list",
		Data: []schemas.EmbeddingData{
			{
				Index:  0,
				Object: "embedding",
				Embedding: schemas.EmbeddingStruct{
					EmbeddingArray: response.Embedding,
				},
			},
		},
		Usage: &schemas.AegisLLMUsage{
			PromptTokens: response.InputTextTokenCount,
			TotalTokens:  response.InputTextTokenCount,
		},
	}

	return aegisResponse
}

// ToBedrockCohereEmbeddingRequest converts a Aegis embedding request to Bedrock Cohere format
// Reuses the Cohere converter since the format is identical
func ToBedrockCohereEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) (*cohere.CohereEmbeddingRequest, error) {
	if aegisReq == nil {
		return nil, fmt.Errorf("aegis embedding request is nil")
	}

	// Reuse Cohere's converter - the format is identical for Bedrock
	cohereReq := cohere.ToCohereEmbeddingRequest(aegisReq)
	if cohereReq == nil {
		return nil, fmt.Errorf("failed to convert to Cohere embedding request")
	}

	return cohereReq, nil
}

// DetermineEmbeddingModelType determines the embedding model type from the model name
func DetermineEmbeddingModelType(model string) (string, error) {
	switch {
	case strings.Contains(model, "amazon.titan-embed-text"):
		return "titan", nil
	case strings.Contains(model, "cohere.embed"):
		return "cohere", nil
	default:
		return "", fmt.Errorf("unsupported embedding model: %s", model)
	}
}
