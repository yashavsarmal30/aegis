package bedrock

import (
	"fmt"
	"sort"
	"strings"

	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToBedrockRerankRequest converts a Aegis rerank request into Bedrock Agent Runtime format.
func ToBedrockRerankRequest(aegisReq *schemas.AegisRerankRequest, modelARN string) (*BedrockRerankRequest, error) {
	if aegisReq == nil {
		return nil, fmt.Errorf("aegis rerank request is nil")
	}
	if strings.TrimSpace(modelARN) == "" {
		return nil, fmt.Errorf("bedrock rerank model ARN is empty")
	}
	if len(aegisReq.Documents) == 0 {
		return nil, fmt.Errorf("documents are required for rerank request")
	}

	bedrockReq := &BedrockRerankRequest{
		Queries: []BedrockRerankQuery{
			{
				Type: bedrockRerankQueryTypeText,
				TextQuery: BedrockRerankTextRef{
					Text: aegisReq.Query,
				},
			},
		},
		Sources: make([]BedrockRerankSource, len(aegisReq.Documents)),
		RerankingConfiguration: BedrockRerankingConfiguration{
			Type: bedrockRerankConfigurationTypeBedrock,
			BedrockRerankingConfiguration: BedrockRerankingModelConfiguration{
				ModelConfiguration: BedrockRerankModelConfiguration{
					ModelARN: modelARN,
				},
			},
		},
	}

	for i, doc := range aegisReq.Documents {
		bedrockReq.Sources[i] = BedrockRerankSource{
			Type: bedrockRerankSourceTypeInline,
			InlineDocumentSource: BedrockRerankInlineSource{
				Type: bedrockRerankInlineDocumentTypeText,
				TextDocument: BedrockRerankTextValue{
					Text: doc.Text,
				},
			},
		}
	}

	if aegisReq.Params == nil {
		return bedrockReq, nil
	}

	if aegisReq.Params.TopN != nil {
		topN := *aegisReq.Params.TopN
		if topN < 1 {
			return nil, fmt.Errorf("top_n must be at least 1")
		}
		if topN > len(aegisReq.Documents) {
			topN = len(aegisReq.Documents)
		}
		bedrockReq.RerankingConfiguration.BedrockRerankingConfiguration.NumberOfResults = schemas.Ptr(topN)
	}

	additionalFields := make(map[string]interface{})
	if aegisReq.Params.MaxTokensPerDoc != nil {
		additionalFields["max_tokens_per_doc"] = *aegisReq.Params.MaxTokensPerDoc
	}
	if aegisReq.Params.Priority != nil {
		additionalFields["priority"] = *aegisReq.Params.Priority
	}
	for k, v := range aegisReq.Params.ExtraParams {
		additionalFields[k] = v
	}
	if len(additionalFields) > 0 {
		bedrockReq.RerankingConfiguration.BedrockRerankingConfiguration.ModelConfiguration.AdditionalModelRequestFields = additionalFields
	}

	return bedrockReq, nil
}

// ToAegisRerankResponse converts a Bedrock rerank response into Aegis format.
func (response *BedrockRerankResponse) ToAegisRerankResponse(documents []schemas.RerankDocument, returnDocuments bool) *schemas.AegisRerankResponse {
	if response == nil {
		return nil
	}

	aegisResponse := &schemas.AegisRerankResponse{
		Results: make([]schemas.RerankResult, 0, len(response.Results)),
	}

	for _, result := range response.Results {
		rerankResult := schemas.RerankResult{
			Index:          result.Index,
			RelevanceScore: result.RelevanceScore,
		}
		if result.Document != nil && result.Document.TextDocument != nil {
			rerankResult.Document = &schemas.RerankDocument{
				Text: result.Document.TextDocument.Text,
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

	return aegisResponse
}

// ToAegisRerankRequest converts a Bedrock Agent Runtime rerank request to Aegis format.
func (req *BedrockRerankRequest) ToAegisRerankRequest(ctx *schemas.AegisContext) *schemas.AegisRerankRequest {
	if req == nil {
		return nil
	}

	modelARN := req.RerankingConfiguration.BedrockRerankingConfiguration.ModelConfiguration.ModelARN
	provider, model := schemas.ParseModelString(modelARN, providerUtils.CheckAndSetDefaultProvider(ctx, schemas.Bedrock))

	aegisReq := &schemas.AegisRerankRequest{
		Provider: provider,
		Model:    model,
		Params:   &schemas.RerankParameters{},
	}

	// Extract query from the first query entry
	if len(req.Queries) > 0 {
		aegisReq.Query = req.Queries[0].TextQuery.Text
	}

	// Convert sources to documents
	for _, source := range req.Sources {
		aegisReq.Documents = append(aegisReq.Documents, schemas.RerankDocument{
			Text: source.InlineDocumentSource.TextDocument.Text,
		})
	}

	// Extract TopN from NumberOfResults
	if req.RerankingConfiguration.BedrockRerankingConfiguration.NumberOfResults != nil {
		aegisReq.Params.TopN = req.RerankingConfiguration.BedrockRerankingConfiguration.NumberOfResults
	}

	// Pass AdditionalModelRequestFields as ExtraParams
	if fields := req.RerankingConfiguration.BedrockRerankingConfiguration.ModelConfiguration.AdditionalModelRequestFields; len(fields) > 0 {
		aegisReq.Params.ExtraParams = fields
	}

	return aegisReq
}
