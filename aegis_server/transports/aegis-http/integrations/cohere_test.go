package integrations

import (
	"context"
	"testing"

	"github.com/aegis-ai/ai-security/core/providers/cohere"
	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCreateCohereRouteConfigsIncludesRerank(t *testing.T) {
	routes := CreateCohereRouteConfigs("/cohere")

	assert.Len(t, routes, 4, "should have 4 cohere routes")

	var rerankRoute *RouteConfig
	for i := range routes {
		if routes[i].Path == "/cohere/v2/rerank" && routes[i].Method == "POST" {
			rerankRoute = &routes[i]
			break
		}
	}

	require.NotNil(t, rerankRoute, "rerank route should exist")
	assert.Equal(t, RouteConfigTypeCohere, rerankRoute.Type)
	assert.NotNil(t, rerankRoute.GetHTTPRequestType)
	assert.Equal(t, schemas.RerankRequest, rerankRoute.GetHTTPRequestType(nil))
	assert.NotNil(t, rerankRoute.GetRequestTypeInstance)
	assert.NotNil(t, rerankRoute.RequestConverter)
	assert.NotNil(t, rerankRoute.RerankResponseConverter)
	assert.NotNil(t, rerankRoute.ErrorConverter)

	reqInstance := rerankRoute.GetRequestTypeInstance(context.Background())
	_, ok := reqInstance.(*cohere.CohereRerankRequest)
	assert.True(t, ok, "rerank request instance should be CohereRerankRequest")
}

func TestCohereRerankRouteRequestConverter(t *testing.T) {
	routes := CreateCohereRouteConfigs("/cohere")

	var rerankRoute *RouteConfig
	for i := range routes {
		if routes[i].Path == "/cohere/v2/rerank" {
			rerankRoute = &routes[i]
			break
		}
	}
	require.NotNil(t, rerankRoute)
	require.NotNil(t, rerankRoute.RequestConverter)

	topN := 1
	req := &cohere.CohereRerankRequest{
		Model:     "rerank-v3.5",
		Query:     "what is aegis?",
		Documents: []string{"doc1", "doc2"},
		TopN:      &topN,
	}

	aegisCtx := schemas.NewAegisContext(context.Background(), schemas.NoDeadline)
	aegisReq, err := rerankRoute.RequestConverter(aegisCtx, req)
	require.NoError(t, err)
	require.NotNil(t, aegisReq)
	require.NotNil(t, aegisReq.RerankRequest)

	assert.Equal(t, schemas.Cohere, aegisReq.RerankRequest.Provider)
	assert.Equal(t, "rerank-v3.5", aegisReq.RerankRequest.Model)
	assert.Equal(t, "what is aegis?", aegisReq.RerankRequest.Query)
	require.Len(t, aegisReq.RerankRequest.Documents, 2)
	assert.Equal(t, "doc1", aegisReq.RerankRequest.Documents[0].Text)
	assert.Equal(t, "doc2", aegisReq.RerankRequest.Documents[1].Text)
	require.NotNil(t, aegisReq.RerankRequest.Params)
	require.NotNil(t, aegisReq.RerankRequest.Params.TopN)
	assert.Equal(t, 1, *aegisReq.RerankRequest.Params.TopN)
}

func TestCohereRerankResponseConverterUsesRawResponse(t *testing.T) {
	routes := CreateCohereRouteConfigs("/cohere")

	var rerankRoute *RouteConfig
	for i := range routes {
		if routes[i].Path == "/cohere/v2/rerank" {
			rerankRoute = &routes[i]
			break
		}
	}
	require.NotNil(t, rerankRoute)
	require.NotNil(t, rerankRoute.RerankResponseConverter)

	raw := map[string]interface{}{"id": "r-123", "results": []interface{}{}}
	resp := &schemas.AegisRerankResponse{
		ExtraFields: schemas.AegisResponseExtraFields{
			Provider:    schemas.Cohere,
			RawResponse: raw,
		},
	}

	converted, err := rerankRoute.RerankResponseConverter(nil, resp)
	require.NoError(t, err)
	assert.Equal(t, raw, converted)
}
