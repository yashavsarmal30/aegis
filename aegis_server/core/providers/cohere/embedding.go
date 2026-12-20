package cohere

import (
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToCohereEmbeddingRequest converts a Aegis embedding request to Cohere format
func ToCohereEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) *CohereEmbeddingRequest {
	if aegisReq == nil || aegisReq.Input == nil || (aegisReq.Input.Text == nil && aegisReq.Input.Texts == nil) {
		return nil
	}

	embeddingInput := aegisReq.Input
	cohereReq := &CohereEmbeddingRequest{
		Model: aegisReq.Model,
	}

	texts := []string{}
	if embeddingInput.Text != nil {
		texts = append(texts, *embeddingInput.Text)
	} else {
		texts = embeddingInput.Texts
	}

	// Convert texts from Aegis format
	if len(texts) > 0 {
		cohereReq.Texts = texts
	}

	// Set default input type if not specified in extra params
	cohereReq.InputType = "search_document" // Default value

	if aegisReq.Params != nil {
		cohereReq.OutputDimension = aegisReq.Params.Dimensions
		cohereReq.ExtraParams = aegisReq.Params.ExtraParams
		if aegisReq.Params.ExtraParams != nil {
			if maxTokens, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["max_tokens"]); ok {
				delete(cohereReq.ExtraParams, "max_tokens")
				cohereReq.MaxTokens = maxTokens
			}
		}
	}

	// Handle extra params
	if aegisReq.Params != nil && aegisReq.Params.ExtraParams != nil {
		// Input type
		if inputType, ok := schemas.SafeExtractString(aegisReq.Params.ExtraParams["input_type"]); ok {
			delete(cohereReq.ExtraParams, "input_type")
			cohereReq.InputType = inputType
		}

		// Embedding types
		if embeddingTypes, ok := schemas.SafeExtractStringSlice(aegisReq.Params.ExtraParams["embedding_types"]); ok {
			if len(embeddingTypes) > 0 {
				delete(cohereReq.ExtraParams, "embedding_types")
				cohereReq.EmbeddingTypes = embeddingTypes
			}
		}

		// Truncate
		if truncate, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["truncate"]); ok {
			delete(cohereReq.ExtraParams, "truncate")
			cohereReq.Truncate = truncate
		}
	}

	return cohereReq
}

// ToAegisEmbeddingRequest converts a Cohere embedding request to Aegis format
func (req *CohereEmbeddingRequest) ToAegisEmbeddingRequest(ctx *schemas.AegisContext) *schemas.AegisEmbeddingRequest {
	if req == nil {
		return nil
	}

	provider, model := schemas.ParseModelString(req.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.Cohere))

	aegisReq := &schemas.AegisEmbeddingRequest{
		Provider: provider,
		Model:    model,
		Input:    &schemas.EmbeddingInput{},
		Params:   &schemas.EmbeddingParameters{},
	}

	// Convert texts
	if len(req.Texts) > 0 {
		if len(req.Texts) == 1 {
			aegisReq.Input.Text = &req.Texts[0]
		} else {
			aegisReq.Input.Texts = req.Texts
		}
	}

	// Convert parameters
	if req.OutputDimension != nil {
		aegisReq.Params.Dimensions = req.OutputDimension
	}

	// Convert extra params
	extraParams := make(map[string]interface{})
	if req.InputType != "" {
		extraParams["input_type"] = req.InputType
	}
	if req.EmbeddingTypes != nil {
		extraParams["embedding_types"] = req.EmbeddingTypes
	}
	if req.Truncate != nil {
		extraParams["truncate"] = *req.Truncate
	}
	if req.MaxTokens != nil {
		extraParams["max_tokens"] = *req.MaxTokens
	}
	if len(extraParams) > 0 {
		aegisReq.Params.ExtraParams = extraParams
	}

	return aegisReq
}

// ToAegisEmbeddingResponse converts a Cohere embedding response to Aegis format
func (response *CohereEmbeddingResponse) ToAegisEmbeddingResponse() *schemas.AegisEmbeddingResponse {
	if response == nil {
		return nil
	}

	aegisResponse := &schemas.AegisEmbeddingResponse{
		Object: "list",
	}

	// Convert embeddings data
	if response.Embeddings != nil {
		var aegisEmbeddings []schemas.EmbeddingData

		// Handle different embedding types - prioritize float embeddings
		if response.Embeddings.Float != nil {
			for i, embedding := range response.Embeddings.Float {
				aegisEmbedding := schemas.EmbeddingData{
					Object: "embedding",
					Index:  i,
					Embedding: schemas.EmbeddingStruct{
						EmbeddingArray: embedding,
					},
				}
				aegisEmbeddings = append(aegisEmbeddings, aegisEmbedding)
			}
		} else if response.Embeddings.Base64 != nil {
			// Handle base64 embeddings as strings
			for i, embedding := range response.Embeddings.Base64 {
				aegisEmbedding := schemas.EmbeddingData{
					Object: "embedding",
					Index:  i,
					Embedding: schemas.EmbeddingStruct{
						EmbeddingStr: &embedding,
					},
				}
				aegisEmbeddings = append(aegisEmbeddings, aegisEmbedding)
			}
		}
		// Note: Int8, Uint8, Binary, Ubinary types would need special handling
		// depending on how Aegis wants to represent them

		aegisResponse.Data = aegisEmbeddings
	}

	// Convert usage information
	if response.Meta != nil {
		if response.Meta.Tokens != nil {
			aegisResponse.Usage = &schemas.AegisLLMUsage{}
			if response.Meta.Tokens.InputTokens != nil {
				aegisResponse.Usage.PromptTokens = int(*response.Meta.Tokens.InputTokens)
			}
			if response.Meta.Tokens.OutputTokens != nil {
				aegisResponse.Usage.CompletionTokens = int(*response.Meta.Tokens.OutputTokens)
			}
			aegisResponse.Usage.TotalTokens = aegisResponse.Usage.PromptTokens + aegisResponse.Usage.CompletionTokens
		} else if response.Meta.BilledUnits != nil {
			aegisResponse.Usage = &schemas.AegisLLMUsage{}
			if response.Meta.BilledUnits.InputTokens != nil {
				aegisResponse.Usage.PromptTokens = int(*response.Meta.BilledUnits.InputTokens)
			}
			if response.Meta.BilledUnits.OutputTokens != nil {
				aegisResponse.Usage.CompletionTokens = int(*response.Meta.BilledUnits.OutputTokens)
			}
			aegisResponse.Usage.TotalTokens = aegisResponse.Usage.PromptTokens + aegisResponse.Usage.CompletionTokens
		}
	}

	return aegisResponse
}
