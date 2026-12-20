package gemini

import (
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToGeminiEmbeddingRequest converts a AegisRequest with embedding input to Gemini's batch embedding request format
// GeminiGenerationRequest contains requests array for batch embed content endpoint
func ToGeminiEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) *GeminiBatchEmbeddingRequest {
	if aegisReq == nil || aegisReq.Input == nil || (aegisReq.Input.Text == nil && aegisReq.Input.Texts == nil) {
		return nil
	}

	embeddingInput := aegisReq.Input

	// Collect all texts to embed
	var texts []string
	if embeddingInput.Text != nil {
		texts = append(texts, *embeddingInput.Text)
	}
	if len(embeddingInput.Texts) > 0 {
		texts = append(texts, embeddingInput.Texts...)
	}

	if len(texts) == 0 {
		return nil
	}

	// Create batch embedding request with one request per text
	batchRequest := &GeminiBatchEmbeddingRequest{
		Requests: make([]GeminiEmbeddingRequest, len(texts)),
	}
	if aegisReq.Params != nil {
		batchRequest.ExtraParams = aegisReq.Params.ExtraParams
	}

	// Create individual embedding requests for each text
	for i, text := range texts {
		embeddingReq := GeminiEmbeddingRequest{
			Model: "models/" + aegisReq.Model,
			Content: &Content{
				Parts: []*Part{
					{
						Text: text,
					},
				},
			},
		}

		// Add parameters if available
		if aegisReq.Params != nil {
			if aegisReq.Params.Dimensions != nil {
				embeddingReq.OutputDimensionality = aegisReq.Params.Dimensions
			}

			// Handle extra parameters
			if aegisReq.Params.ExtraParams != nil {
				if taskType, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["taskType"]); ok {
					delete(batchRequest.ExtraParams, "taskType")
					embeddingReq.TaskType = taskType
				}
				if title, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["title"]); ok {
					delete(batchRequest.ExtraParams, "title")
					embeddingReq.Title = title
				}
			}
		}

		batchRequest.Requests[i] = embeddingReq
	}

	return batchRequest
}

// ToGeminiEmbeddingResponse converts a AegisResponse with embedding data to Gemini's embedding response format
func ToGeminiEmbeddingResponse(aegisResp *schemas.AegisEmbeddingResponse) *GeminiEmbeddingResponse {
	if aegisResp == nil || len(aegisResp.Data) == 0 {
		return nil
	}

	geminiResp := &GeminiEmbeddingResponse{
		Embeddings: make([]GeminiEmbedding, len(aegisResp.Data)),
	}

	// Convert each embedding from Aegis format to Gemini format
	for i, embedding := range aegisResp.Data {
		var values []float32

		// Extract embedding values from AegisEmbeddingResponse
		if embedding.Embedding.EmbeddingArray != nil {
			values = embedding.Embedding.EmbeddingArray
		} else if len(embedding.Embedding.Embedding2DArray) > 0 {
			// If it's a 2D array, take the first array
			values = embedding.Embedding.Embedding2DArray[0]
		}

		geminiEmbedding := GeminiEmbedding{
			Values: values,
		}

		// Add statistics if available (token count from usage metadata)
		if aegisResp.Usage != nil {
			geminiEmbedding.Statistics = &ContentEmbeddingStatistics{
				TokenCount: int32(aegisResp.Usage.PromptTokens),
			}
		}

		geminiResp.Embeddings[i] = geminiEmbedding
	}

	// Set metadata if available (for Vertex API compatibility)
	if aegisResp.Usage != nil {
		geminiResp.Metadata = &EmbedContentMetadata{
			BillableCharacterCount: int32(aegisResp.Usage.PromptTokens),
		}
	}

	return geminiResp
}

// ToAegisEmbeddingResponse converts a Gemini embedding response to AegisEmbeddingResponse format
func ToAegisEmbeddingResponse(geminiResp *GeminiEmbeddingResponse, model string) *schemas.AegisEmbeddingResponse {
	if geminiResp == nil || len(geminiResp.Embeddings) == 0 {
		return nil
	}

	aegisResp := &schemas.AegisEmbeddingResponse{
		Data:   make([]schemas.EmbeddingData, len(geminiResp.Embeddings)),
		Model:  model,
		Object: "list",
	}

	// Convert each embedding from Gemini format to Aegis format
	for i, geminiEmbedding := range geminiResp.Embeddings {
		embeddingData := schemas.EmbeddingData{
			Index:  i,
			Object: "embedding",
			Embedding: schemas.EmbeddingStruct{
				EmbeddingArray: geminiEmbedding.Values,
			},
		}

		aegisResp.Data[i] = embeddingData
	}

	// Convert usage metadata if available
	if geminiResp.Metadata != nil || (len(geminiResp.Embeddings) > 0 && geminiResp.Embeddings[0].Statistics != nil) {
		aegisResp.Usage = &schemas.AegisLLMUsage{}

		// Use statistics from the first embedding if available
		if geminiResp.Embeddings[0].Statistics != nil {
			aegisResp.Usage.PromptTokens = int(geminiResp.Embeddings[0].Statistics.TokenCount)
		} else if geminiResp.Metadata != nil {
			// Fall back to metadata if statistics are not available
			aegisResp.Usage.PromptTokens = int(geminiResp.Metadata.BillableCharacterCount)
		}

		// Set total tokens same as prompt tokens for embeddings
		aegisResp.Usage.TotalTokens = aegisResp.Usage.PromptTokens
	}

	return aegisResp
}

// ToAegisEmbeddingRequest converts a GeminiGenerationRequest to AegisEmbeddingRequest format
func (request *GeminiGenerationRequest) ToAegisEmbeddingRequest(ctx *schemas.AegisContext) *schemas.AegisEmbeddingRequest {
	if request == nil {
		return nil
	}

	provider, model := schemas.ParseModelString(request.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.Gemini))

	// Create the embedding request
	aegisReq := &schemas.AegisEmbeddingRequest{
		Provider:  provider,
		Model:     model,
		Fallbacks: schemas.ParseFallbacks(request.Fallbacks),
	}

	// SDK batch embedding request contains multiple embedding requests with same parameters but different text fields.
	if len(request.Requests) > 0 {
		var texts []string
		for _, req := range request.Requests {
			if req.Content != nil && len(req.Content.Parts) > 0 {
				for _, part := range req.Content.Parts {
					if part != nil && part.Text != "" {
						texts = append(texts, part.Text)
					}
				}
			}
		}
		if len(texts) > 0 {
			aegisReq.Input = &schemas.EmbeddingInput{}
			if len(texts) == 1 {
				aegisReq.Input.Text = &texts[0]
			} else {
				aegisReq.Input.Texts = texts
			}
		}

		embeddingRequest := request.Requests[0]

		// Convert parameters
		if embeddingRequest.OutputDimensionality != nil || embeddingRequest.TaskType != nil || embeddingRequest.Title != nil {
			aegisReq.Params = &schemas.EmbeddingParameters{}

			if embeddingRequest.OutputDimensionality != nil {
				aegisReq.Params.Dimensions = embeddingRequest.OutputDimensionality
			}

			// Handle extra parameters
			if embeddingRequest.TaskType != nil || embeddingRequest.Title != nil {
				aegisReq.Params.ExtraParams = make(map[string]interface{})
				if embeddingRequest.TaskType != nil {
					aegisReq.Params.ExtraParams["taskType"] = embeddingRequest.TaskType
				}
				if embeddingRequest.Title != nil {
					aegisReq.Params.ExtraParams["title"] = embeddingRequest.Title
				}
			}
		}
	}

	// Generation-style requests (e.g., non-Imagen :predict) carry text in contents[].parts[].
	// If no SDK requests[] were provided, derive embedding input from contents.
	if aegisReq.Input == nil {
		var texts []string
		for _, content := range request.Contents {
			for _, part := range content.Parts {
				if part != nil && part.Text != "" {
					texts = append(texts, part.Text)
				}
			}
		}
		if len(texts) > 0 {
			aegisReq.Input = &schemas.EmbeddingInput{}
			if len(texts) == 1 {
				aegisReq.Input.Text = &texts[0]
			} else {
				aegisReq.Input.Texts = texts
			}
		}
	}

	return aegisReq
}
