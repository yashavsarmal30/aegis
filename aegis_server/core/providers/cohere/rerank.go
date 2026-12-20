package cohere

import (
	"sort"

	"github.com/bytedance/sonic"
	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
	"gopkg.in/yaml.v3"
)

// ToCohereRerankRequest converts a Aegis rerank request to Cohere format
func ToCohereRerankRequest(aegisReq *schemas.AegisRerankRequest) *CohereRerankRequest {
	if aegisReq == nil {
		return nil
	}

	cohereReq := &CohereRerankRequest{
		Model: aegisReq.Model,
		Query: aegisReq.Query,
	}

	// Cohere v2 expects documents as a list of strings.
	documents := make([]string, len(aegisReq.Documents))
	for i, doc := range aegisReq.Documents {
		documents[i] = formatCohereRerankDocument(doc)
	}
	cohereReq.Documents = documents

	if aegisReq.Params != nil {
		cohereReq.TopN = aegisReq.Params.TopN
		cohereReq.MaxTokensPerDoc = aegisReq.Params.MaxTokensPerDoc
		cohereReq.Priority = aegisReq.Params.Priority
		cohereReq.ExtraParams = aegisReq.Params.ExtraParams
	}

	return cohereReq
}

// ToAegisRerankRequest converts a Cohere rerank request to Aegis format
func (req *CohereRerankRequest) ToAegisRerankRequest(ctx *schemas.AegisContext) *schemas.AegisRerankRequest {
	if req == nil {
		return nil
	}

	provider, model := schemas.ParseModelString(req.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.Cohere))

	aegisReq := &schemas.AegisRerankRequest{
		Provider: provider,
		Model:    model,
		Query:    req.Query,
		Params:   &schemas.RerankParameters{},
	}

	// Convert documents
	for _, doc := range req.Documents {
		aegisReq.Documents = append(aegisReq.Documents, schemas.RerankDocument{
			Text: doc,
		})
	}

	if req.TopN != nil {
		aegisReq.Params.TopN = req.TopN
	}
	if req.MaxTokensPerDoc != nil {
		aegisReq.Params.MaxTokensPerDoc = req.MaxTokensPerDoc
	}
	if req.Priority != nil {
		aegisReq.Params.Priority = req.Priority
	}
	if req.ExtraParams != nil {
		aegisReq.Params.ExtraParams = req.ExtraParams
	}

	return aegisReq
}

// ToAegisRerankResponse converts a Cohere rerank response to Aegis format.
func (response *CohereRerankResponse) ToAegisRerankResponse(documents []schemas.RerankDocument, returnDocuments bool) *schemas.AegisRerankResponse {
	if response == nil {
		return nil
	}

	aegisResponse := &schemas.AegisRerankResponse{
		ID: response.ID,
	}

	// Convert results
	for _, result := range response.Results {
		rerankResult := schemas.RerankResult{
			Index:          result.Index,
			RelevanceScore: result.RelevanceScore,
		}

		// Convert document if present
		if len(result.Document) > 0 {
			var docMap map[string]interface{}
			if err := sonic.Unmarshal(result.Document, &docMap); err == nil {
				doc := &schemas.RerankDocument{}
				populated := false
				if text, ok := docMap["text"].(string); ok {
					doc.Text = text
					populated = true
				}
				if id, ok := docMap["id"].(string); ok {
					doc.ID = &id
					populated = true
				}
				// Collect metadata: unwrap "metadata"/"meta" keys to avoid nesting
				meta := make(map[string]interface{})
				if rawMeta, ok := docMap["metadata"].(map[string]interface{}); ok {
					for k, v := range rawMeta {
						meta[k] = v
					}
				} else if rawMeta, ok := docMap["meta"].(map[string]interface{}); ok {
					for k, v := range rawMeta {
						meta[k] = v
					}
				}
				for k, v := range docMap {
					if k != "text" && k != "id" && k != "metadata" && k != "meta" {
						meta[k] = v
					}
				}
				if len(meta) > 0 {
					doc.Meta = meta
					populated = true
				}
				if populated {
					rerankResult.Document = doc
				}
			}
		}

		aegisResponse.Results = append(aegisResponse.Results, rerankResult)
	}
	sort.SliceStable(aegisResponse.Results, func(i, j int) bool {
		if aegisResponse.Results[i].RelevanceScore == aegisResponse.Results[j].RelevanceScore {
			return aegisResponse.Results[i].Index < aegisResponse.Results[j].Index
		}
		return aegisResponse.Results[i].RelevanceScore > aegisResponse.Results[j].RelevanceScore
	})
	if returnDocuments {
		for i := range aegisResponse.Results {
			resultIndex := aegisResponse.Results[i].Index
			if resultIndex >= 0 && resultIndex < len(documents) {
				aegisResponse.Results[i].Document = schemas.Ptr(documents[resultIndex])
			}
		}
	}

	// Convert usage information
	if response.Meta != nil {
		promptTokens := 0
		completionTokens := 0
		hasTokenUsage := false
		if response.Meta.Tokens != nil {
			if response.Meta.Tokens.InputTokens != nil {
				promptTokens = int(*response.Meta.Tokens.InputTokens)
				hasTokenUsage = true
			}
			if response.Meta.Tokens.OutputTokens != nil {
				completionTokens = int(*response.Meta.Tokens.OutputTokens)
				hasTokenUsage = true
			}
		} else if response.Meta.BilledUnits != nil {
			if response.Meta.BilledUnits.InputTokens != nil {
				promptTokens = int(*response.Meta.BilledUnits.InputTokens)
				hasTokenUsage = true
			}
			if response.Meta.BilledUnits.OutputTokens != nil {
				completionTokens = int(*response.Meta.BilledUnits.OutputTokens)
				hasTokenUsage = true
			}
		}
		if hasTokenUsage {
			aegisResponse.Usage = &schemas.AegisLLMUsage{
				PromptTokens:     promptTokens,
				CompletionTokens: completionTokens,
				TotalTokens:      promptTokens + completionTokens,
			}
		}
	}

	return aegisResponse
}

func formatCohereRerankDocument(doc schemas.RerankDocument) string {
	if doc.ID == nil && len(doc.Meta) == 0 {
		return doc.Text
	}

	// Keep metadata/id available by encoding a structured string document.
	documentPayload := map[string]interface{}{
		"text": doc.Text,
	}
	if doc.ID != nil {
		documentPayload["id"] = *doc.ID
	}
	if len(doc.Meta) > 0 {
		documentPayload["metadata"] = doc.Meta
	}

	encoded, err := yaml.Marshal(documentPayload)
	if err != nil {
		return doc.Text
	}
	return string(encoded)
}
