package gemini

import (
	"fmt"
	"strings"

	"github.com/aegis-ai/ai-security/core/providers/utils"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAegisTranscriptionRequest converts a GeminiGenerationRequest to a AegisTranscriptionRequest
func (request *GeminiGenerationRequest) ToAegisTranscriptionRequest(ctx *schemas.AegisContext) (*schemas.AegisTranscriptionRequest, error) {
	provider, model := schemas.ParseModelString(request.Model, utils.CheckAndSetDefaultProvider(ctx, schemas.Gemini))

	aegisReq := &schemas.AegisTranscriptionRequest{
		Provider: provider,
		Model:    model,
	}

	// Extract audio data and prompt from contents
	var promptText string
	var audioData []byte
	var audioMimeType string

	for _, content := range request.Contents {
		for _, part := range content.Parts {
			// Extract text prompt
			if part.Text != "" {
				if promptText != "" {
					promptText += " "
				}
				promptText += part.Text
			}

			// Extract audio data from inline data
			if part.InlineData != nil && strings.HasPrefix(strings.ToLower(part.InlineData.MIMEType), "audio/") {
				decodedData, err := decodeBase64StringToBytes(part.InlineData.Data)
				if err != nil {
					return nil, fmt.Errorf("failed to decode base64 audio data: %v", err)
				}
				audioData = append(audioData, decodedData...)
				if audioMimeType == "" {
					audioMimeType = part.InlineData.MIMEType
				}
			}

			// Extract audio data from file data (would need to be fetched separately in real scenario)
			// For now, we just note the file URI in extra params
			if part.FileData != nil && strings.HasPrefix(strings.ToLower(part.FileData.MIMEType), "audio/") {
				if aegisReq.Params == nil {
					aegisReq.Params = &schemas.TranscriptionParameters{}
				}
				if aegisReq.Params.ExtraParams == nil {
					aegisReq.Params.ExtraParams = make(map[string]interface{})
				}
				aegisReq.Params.ExtraParams["file_uri"] = part.FileData.FileURI
				if audioMimeType == "" {
					audioMimeType = part.FileData.MIMEType
				}
			}
		}
	}

	// Set the audio input
	aegisReq.Input = &schemas.TranscriptionInput{
		File: audioData,
	}

	// Set parameters
	if aegisReq.Params == nil {
		aegisReq.Params = &schemas.TranscriptionParameters{}
	}

	// Set prompt if provided
	if promptText != "" {
		aegisReq.Params.Prompt = &promptText
	}

	// Handle safety settings from request
	if len(request.SafetySettings) > 0 {
		if aegisReq.Params.ExtraParams == nil {
			aegisReq.Params.ExtraParams = make(map[string]interface{})
		}
		aegisReq.Params.ExtraParams["safety_settings"] = request.SafetySettings
	}

	// Handle cached content
	if request.CachedContent != "" {
		if aegisReq.Params.ExtraParams == nil {
			aegisReq.Params.ExtraParams = make(map[string]interface{})
		}
		aegisReq.Params.ExtraParams["cached_content"] = request.CachedContent
	}

	// Handle labels
	if len(request.Labels) > 0 {
		if aegisReq.Params.ExtraParams == nil {
			aegisReq.Params.ExtraParams = make(map[string]interface{})
		}
		aegisReq.Params.ExtraParams["labels"] = request.Labels
	}

	return aegisReq, nil
}

func ToGeminiTranscriptionRequest(aegisReq *schemas.AegisTranscriptionRequest) *GeminiGenerationRequest {
	if aegisReq == nil {
		return nil
	}

	// Create the base Gemini generation request
	geminiReq := &GeminiGenerationRequest{
		Model: aegisReq.Model,
	}

	// Convert parameters to generation config
	if aegisReq.Params != nil {
		geminiReq.ExtraParams = aegisReq.Params.ExtraParams
		// Handle extra parameters
		if aegisReq.Params.ExtraParams != nil {
			// Safety settings
			if safetySettings, ok := schemas.SafeExtractFromMap(aegisReq.Params.ExtraParams, "safety_settings"); ok {
				delete(geminiReq.ExtraParams, "safety_settings")
				if settings, ok := SafeExtractSafetySettings(safetySettings); ok {
					geminiReq.SafetySettings = settings
				}
			}

			// Cached content
			if cachedContent, ok := schemas.SafeExtractString(aegisReq.Params.ExtraParams["cached_content"]); ok {
				delete(geminiReq.ExtraParams, "cached_content")
				geminiReq.CachedContent = cachedContent
			}

			// Labels
			if labels, ok := schemas.SafeExtractFromMap(aegisReq.Params.ExtraParams, "labels"); ok {
				if labelMap, ok := schemas.SafeExtractStringMap(labels); ok {
					delete(geminiReq.ExtraParams, "labels")
					geminiReq.Labels = labelMap
				}
			}
		}
	}

	// Determine the prompt text
	var prompt string
	if aegisReq.Params != nil && aegisReq.Params.Prompt != nil {
		prompt = *aegisReq.Params.Prompt
	} else {
		prompt = "Generate a transcript of the speech."
	}

	// Create parts for the transcription request
	parts := []*Part{
		{
			Text: prompt,
		},
	}

	// Add audio file if present
	if len(aegisReq.Input.File) > 0 {
		parts = append(parts, &Part{
			InlineData: &Blob{
				MIMEType: utils.DetectAudioMimeType(aegisReq.Input.File),
				Data:     encodeBytesToBase64String(aegisReq.Input.File),
			},
		})
	}

	geminiReq.Contents = []Content{
		{
			Parts: parts,
		},
	}

	return geminiReq
}

// ToAegisTranscriptionResponse converts a GenerateContentResponse to a AegisTranscriptionResponse
func (response *GenerateContentResponse) ToAegisTranscriptionResponse() *schemas.AegisTranscriptionResponse {
	aegisResp := &schemas.AegisTranscriptionResponse{}

	// Process candidates to extract text content
	if len(response.Candidates) > 0 {
		candidate := response.Candidates[0]
		if candidate.Content != nil && len(candidate.Content.Parts) > 0 {
			var textContent string

			// Extract text content from all parts
			for _, part := range candidate.Content.Parts {
				if part.Text != "" {
					textContent += part.Text
				}
			}

			if textContent != "" {
				aegisResp.Text = textContent
				aegisResp.Task = schemas.Ptr("transcribe")

				// Set usage information with modality details
				aegisResp.Usage = convertGeminiUsageMetadataToTranscriptionUsage(response.UsageMetadata)
			}
		}
	}

	return aegisResp
}

// ToGeminiTranscriptionResponse converts a AegisTranscriptionResponse to Gemini's GenerateContentResponse
func ToGeminiTranscriptionResponse(aegisResp *schemas.AegisTranscriptionResponse) *GenerateContentResponse {
	if aegisResp == nil {
		return nil
	}

	genaiResp := &GenerateContentResponse{}

	candidate := &Candidate{
		Content: &Content{
			Parts: []*Part{
				{
					Text: aegisResp.Text,
				},
			},
			Role: string(RoleModel),
		},
	}

	// Set usage metadata from transcription usage with modality details
	genaiResp.UsageMetadata = convertAegisTranscriptionUsageToGeminiUsageMetadata(aegisResp.Usage)

	genaiResp.Candidates = []*Candidate{candidate}
	return genaiResp
}
