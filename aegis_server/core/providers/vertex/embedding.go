package vertex

import (
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToVertexEmbeddingRequest converts a Aegis embedding request to Vertex AI format
func ToVertexEmbeddingRequest(aegisReq *schemas.AegisEmbeddingRequest) *VertexEmbeddingRequest {
	if aegisReq == nil || aegisReq.Input == nil || (aegisReq.Input.Text == nil && aegisReq.Input.Texts == nil) {
		return nil
	}
	// Create the request
	vertexReq := &VertexEmbeddingRequest{}
	if aegisReq.Params != nil {
		vertexReq.ExtraParams = aegisReq.Params.ExtraParams
	}
	var texts []string
	if aegisReq.Input.Text != nil {
		texts = []string{*aegisReq.Input.Text}
	} else {
		texts = aegisReq.Input.Texts
	}

	// Create instances for each text
	instances := make([]VertexEmbeddingInstance, 0, len(texts))
	for _, text := range texts {
		instance := VertexEmbeddingInstance{
			Content: text,
		}

		// Add optional task_type and title from params
		if aegisReq.Params != nil {
			if taskTypeStr, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["task_type"]); ok {
				delete(vertexReq.ExtraParams, "task_type")
				instance.TaskType = taskTypeStr
			}
			if title, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["title"]); ok {
				delete(vertexReq.ExtraParams, "title")
				instance.Title = title
			}
		}

		instances = append(instances, instance)
	}
	vertexReq.Instances = instances
	// Add parameters if present
	if aegisReq.Params != nil {
		parameters := &VertexEmbeddingParameters{}

		// Set autoTruncate (defaults to true)
		autoTruncate := true
		if aegisReq.Params.ExtraParams != nil {
			if autoTruncateVal, ok := schemas.SafeExtractBool(aegisReq.Params.ExtraParams["autoTruncate"]); ok {
				delete(vertexReq.ExtraParams, "autoTruncate")
				autoTruncate = autoTruncateVal
			}
		}
		parameters.AutoTruncate = &autoTruncate

		// Add outputDimensionality if specified
		if aegisReq.Params.Dimensions != nil {
			delete(vertexReq.ExtraParams, "dimensions")
			parameters.OutputDimensionality = aegisReq.Params.Dimensions
		}

		vertexReq.Parameters = parameters
	}

	return vertexReq
}

// ToAegisEmbeddingResponse converts a Vertex AI embedding response to Aegis format
func (response *VertexEmbeddingResponse) ToAegisEmbeddingResponse() *schemas.AegisEmbeddingResponse {
	if response == nil || len(response.Predictions) == 0 {
		return nil
	}

	// Convert predictions to Aegis embeddings
	embeddings := make([]schemas.EmbeddingData, 0, len(response.Predictions))
	var usage *schemas.AegisLLMUsage

	for i, prediction := range response.Predictions {
		if prediction.Embeddings == nil || len(prediction.Embeddings.Values) == 0 {
			continue
		}

		// Convert float64 values to float32 for Aegis format
		embeddingFloat32 := make([]float32, 0, len(prediction.Embeddings.Values))
		for _, v := range prediction.Embeddings.Values {
			embeddingFloat32 = append(embeddingFloat32, float32(v))
		}

		// Create embedding object
		embedding := schemas.EmbeddingData{
			Object: "embedding",
			Embedding: schemas.EmbeddingStruct{
				EmbeddingArray: embeddingFloat32,
			},
			Index: i,
		}

		// Extract statistics if available
		if prediction.Embeddings.Statistics != nil {
			if usage == nil {
				usage = &schemas.AegisLLMUsage{}
			}
			usage.TotalTokens += prediction.Embeddings.Statistics.TokenCount
			usage.PromptTokens += prediction.Embeddings.Statistics.TokenCount
		}

		embeddings = append(embeddings, embedding)
	}

	return &schemas.AegisEmbeddingResponse{
		Object: "list",
		Data:   embeddings,
		Usage:  usage,
		ExtraFields: schemas.AegisResponseExtraFields{
			RequestType: schemas.EmbeddingRequest,
			Provider:    schemas.Vertex,
		},
	}
}
