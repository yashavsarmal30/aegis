package nebius

import (
	"fmt"
	"strconv"
	"strings"

	schemas "github.com/aegis-ai/ai-security/core/schemas"
)

// ToNebiusImageGenerationRequest converts a aegis image generation request to nebius format.
func (provider *NebiusProvider) ToNebiusImageGenerationRequest(aegisReq *schemas.AegisImageGenerationRequest) (*NebiusImageGenerationRequest, error) {
	if aegisReq == nil || aegisReq.Input == nil {
		return nil, fmt.Errorf("aegis request is nil or input is nil")
	}

	req := &NebiusImageGenerationRequest{
		Model:  &aegisReq.Model,
		Prompt: &aegisReq.Input.Prompt,
	}

	if aegisReq.Params != nil {

		if aegisReq.Params.ResponseFormat != nil {
			req.ResponseFormat = aegisReq.Params.ResponseFormat
		}

		if aegisReq.Params.Size != nil && strings.TrimSpace(strings.ToLower(*aegisReq.Params.Size)) != "auto" {
			size := strings.Split(strings.TrimSpace(strings.ToLower(*aegisReq.Params.Size)), "x")
			if len(size) != 2 {
				return nil, fmt.Errorf("invalid size format: expected 'WIDTHxHEIGHT', got %q", *aegisReq.Params.Size)
			}

			width, err := strconv.Atoi(size[0])
			if err != nil {
				return nil, fmt.Errorf("invalid width in size %q: %w", *aegisReq.Params.Size, err)
			}

			height, err := strconv.Atoi(size[1])
			if err != nil {
				return nil, fmt.Errorf("invalid height in size %q: %w", *aegisReq.Params.Size, err)
			}

			req.Width = &width
			req.Height = &height
		}
		if aegisReq.Params.OutputFormat != nil {
			req.ResponseExtension = aegisReq.Params.OutputFormat
		}
		if req.ResponseExtension != nil && strings.ToLower(*req.ResponseExtension) == "jpeg" {
			req.ResponseExtension = schemas.Ptr("jpg")
		}
		if aegisReq.Params.Seed != nil {
			req.Seed = aegisReq.Params.Seed
		}
		if aegisReq.Params.NegativePrompt != nil {
			req.NegativePrompt = aegisReq.Params.NegativePrompt
		}
		if aegisReq.Params.NumInferenceSteps != nil {
			req.NumInferenceSteps = aegisReq.Params.NumInferenceSteps
		}
		// Handle extra params
		if aegisReq.Params.ExtraParams != nil {
			req.ExtraParams = aegisReq.Params.ExtraParams
			// Map guidance_scale
			if v, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["guidance_scale"]); ok {
				delete(req.ExtraParams, "guidance_scale")
				req.GuidanceScale = v
			}

			// Map loras in array format [{"url": "...", "scale": ...}]
			if lorasValue, exists := aegisReq.Params.ExtraParams["loras"]; exists && lorasValue != nil {
				delete(req.ExtraParams, "loras")
				// Check if lorasValue is an array of maps
				if lorasArray, ok := lorasValue.([]interface{}); ok {
					for _, item := range lorasArray {
						if loraMap, ok := item.(map[string]interface{}); ok {
							if url, ok := schemas.SafeExtractString(loraMap["url"]); ok {
								if scale, ok := schemas.SafeExtractInt(loraMap["scale"]); ok {
									req.Loras = append(req.Loras, NebiusLora{URL: url, Scale: scale})
								}
							}
						}
					}
				}
			}
		}
	}
	return req, nil
}

// ToAegisImageResponse converts a nebius image generation response to aegis format.
func ToAegisImageResponse(nebiusResponse *NebiusImageGenerationResponse) *schemas.AegisImageGenerationResponse {
	if nebiusResponse == nil {
		return nil
	}

	data := make([]schemas.ImageData, len(nebiusResponse.Data))
	for i, img := range nebiusResponse.Data {
		data[i] = schemas.ImageData{
			URL:           img.URL,
			B64JSON:       img.B64JSON,
			RevisedPrompt: img.RevisedPrompt,
			Index:         i,
		}
	}
	return &schemas.AegisImageGenerationResponse{
		ID:   nebiusResponse.Id,
		Data: data,
	}
}
