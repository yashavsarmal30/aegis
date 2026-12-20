package replicate

import (
	"github.com/bytedance/sonic"
	schemas "github.com/aegis-ai/ai-security/core/schemas"
)

// parseReplicateError parses Replicate API error response
func parseReplicateError(body []byte, statusCode int) *schemas.AegisError {
	var replicateErr ReplicateError
	if err := sonic.Unmarshal(body, &replicateErr); err == nil && replicateErr.Detail != "" {
		return &schemas.AegisError{
			IsAegisError: false,
			StatusCode:     &statusCode,
			Error: &schemas.ErrorField{
				Message: replicateErr.Detail,
			},
			ExtraFields: schemas.AegisErrorExtraFields{
				Provider: schemas.Replicate,
			},
		}
	}

	// Fallback to generic error
	return &schemas.AegisError{
		IsAegisError: false,
		StatusCode:     &statusCode,
		Error: &schemas.ErrorField{
			Message: string(body),
		},
		ExtraFields: schemas.AegisErrorExtraFields{
			Provider: schemas.Replicate,
		},
	}
}
