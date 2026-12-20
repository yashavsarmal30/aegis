package anthropic

import (
	"time"

	"github.com/aegis-ai/ai-security/core/schemas"
)

// ToAnthropicFileUploadResponse converts a Aegis file upload response to Anthropic format.
func ToAnthropicFileUploadResponse(resp *schemas.AegisFileUploadResponse) *AnthropicFileResponse {
	return &AnthropicFileResponse{
		ID:        resp.ID,
		Type:      resp.Object,
		Filename:  resp.Filename,
		MimeType:  "",
		SizeBytes: resp.Bytes,
		CreatedAt: formatAnthropicFileTimestamp(resp.CreatedAt),
	}
}

// ToAnthropicFileListResponse converts a Aegis file list response to Anthropic format.
func ToAnthropicFileListResponse(resp *schemas.AegisFileListResponse) *AnthropicFileListResponse {
	data := make([]AnthropicFileResponse, len(resp.Data))
	for i, file := range resp.Data {
		data[i] = AnthropicFileResponse{
			ID:        file.ID,
			Type:      file.Object,
			Filename:  file.Filename,
			MimeType:  "",
			SizeBytes: file.Bytes,
			CreatedAt: formatAnthropicFileTimestamp(file.CreatedAt),
		}
	}

	return &AnthropicFileListResponse{
		Data:    data,
		HasMore: resp.HasMore,
	}
}

// ToAnthropicFileRetrieveResponse converts a Aegis file retrieve response to Anthropic format.
func ToAnthropicFileRetrieveResponse(resp *schemas.AegisFileRetrieveResponse) *AnthropicFileResponse {
	return &AnthropicFileResponse{
		ID:        resp.ID,
		Type:      resp.Object,
		Filename:  resp.Filename,
		MimeType:  "", // Not supported in Aegis responses
		SizeBytes: resp.Bytes,
		CreatedAt: formatAnthropicFileTimestamp(resp.CreatedAt),
	}
}

// ToAnthropicFileDeleteResponse converts a Aegis file delete response to Anthropic format.
func ToAnthropicFileDeleteResponse(resp *schemas.AegisFileDeleteResponse) *AnthropicFileDeleteResponse {
	respType := "file"
	if resp.Deleted {
		respType = "file_deleted"
	}
	return &AnthropicFileDeleteResponse{
		ID:   resp.ID,
		Type: respType,
	}
}

// formatAnthropicFileTimestamp converts Unix timestamp to Anthropic ISO timestamp format.
func formatAnthropicFileTimestamp(unixTime int64) string {
	if unixTime == 0 {
		return ""
	}
	return time.Unix(unixTime, 0).UTC().Format(time.RFC3339)
}
