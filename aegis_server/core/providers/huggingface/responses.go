package huggingface

import (
	"fmt"

	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToHuggingFaceResponsesRequest converts a Aegis Responses request into the Hugging Face
// chat-completions payload that the provider already understands.
func ToHuggingFaceResponsesRequest(aegisReq *schemas.AegisResponsesRequest) (*HuggingFaceChatRequest, error) {
	if aegisReq == nil {
		return nil, nil
	}

	chatReq := aegisReq.ToChatRequest()
	if chatReq == nil {
		return nil, fmt.Errorf("failed to convert responses request to chat request")
	}

	hfReq, err := ToHuggingFaceChatCompletionRequest(chatReq)
	if err != nil {
		return nil, err
	}
	if hfReq == nil {
		return nil, fmt.Errorf("failed to convert chat request to Hugging Face request")
	}

	return hfReq, nil
}

// ToAegisResponsesResponseFromHuggingFace converts a Aegis chat response into the
// Aegis Responses response shape, preserving provider metadata.
func ToAegisResponsesResponseFromHuggingFace(resp *schemas.AegisChatResponse, requestedModel string) (*schemas.AegisResponsesResponse, error) {
	if resp == nil {
		return nil, nil
	}

	// Ensure model is set
	if resp.Model == "" {
		resp.Model = requestedModel
	}

	responsesResp := resp.ToAegisResponsesResponse()
	if responsesResp != nil {
		responsesResp.ExtraFields.Provider = schemas.HuggingFace
		responsesResp.ExtraFields.ModelRequested = requestedModel
		responsesResp.ExtraFields.RequestType = schemas.ResponsesRequest
	}

	return responsesResp, nil
}
