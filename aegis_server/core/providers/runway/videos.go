package runway

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/bytedance/sonic"
	providerUtils "github.com/aegis-ai/ai-security/core/providers/utils"
	schemas "github.com/aegis-ai/ai-security/core/schemas"
)

func ToRunwayVideoGenerationRequest(aegisReq *schemas.AegisVideoGenerationRequest) (*RunwayVideoGenerationRequest, error) {
	// three types of video generation requests in runway api
	// 1. image to video
	// 2. text to video
	// 3. video to video
	if aegisReq.Input == nil {
		return nil, fmt.Errorf("input is required")
	}

	request := &RunwayVideoGenerationRequest{
		Model: aegisReq.Model,
		Ratio: schemas.Ptr("1280:720"),
	}

	if isRunwayVeoModel(aegisReq.Model) {
		request.Duration = schemas.Ptr(4)
	} else if isRunwayGenModel(aegisReq.Model) {
		request.Duration = schemas.Ptr(2)
	}

	if aegisReq.Input.Prompt != "" {
		request.PromptText = &aegisReq.Input.Prompt
	}
	if aegisReq.Input.InputReference != nil {
		sanitizedURL, err := schemas.SanitizeImageURL(*aegisReq.Input.InputReference)
		if err != nil {
			return nil, fmt.Errorf("invalid input reference: %w", err)
		}
		request.PromptImage = &PromptImage{
			PromptImageStr: schemas.Ptr(sanitizedURL),
		}
	}

	if aegisReq.Params != nil {
		if aegisReq.Params.Seconds != nil {
			seconds, err := strconv.Atoi(*aegisReq.Params.Seconds)
			if err != nil {
				return nil, fmt.Errorf("invalid seconds value: %w", err)
			}
			request.Duration = &seconds
		}

		if aegisReq.Params.Size != "" {
			// convert 1280x720 to 1280:720
			request.Ratio = schemas.Ptr(strings.Replace(aegisReq.Params.Size, "x", ":", 1))
		}

		if isRunwayVeoModel(aegisReq.Model) {
			if aegisReq.Params.Audio != nil {
				request.Audio = aegisReq.Params.Audio
			}
		}

		if isRunwayGenModel(aegisReq.Model) {
			if aegisReq.Params.Seed != nil {
				request.Seed = aegisReq.Params.Seed
			}
		}

		if aegisReq.Params.VideoURI != nil {
			if !supportsVideoToVideo(aegisReq.Model) {
				return nil, fmt.Errorf("video_uri is not supported for model %s", aegisReq.Model)
			}
			request.VideoURI = aegisReq.Params.VideoURI
		}

		if aegisReq.Params.ExtraParams != nil {
			request.ExtraParams = aegisReq.Params.ExtraParams
			// Handle references for video-to-video generation
			if refsVal := aegisReq.Params.ExtraParams["references"]; refsVal != nil {
				if refs, ok := refsVal.([]Reference); ok && refs != nil {
					request.References = refs
					delete(request.ExtraParams, "references")
				} else if data, err := sonic.Marshal(refsVal); err == nil {
					var refs []Reference
					if sonic.Unmarshal(data, &refs) == nil {
						request.References = refs
						delete(request.ExtraParams, "references")
					}
				}
			}

			// Handle reference images for video generation
			if refImagesVal := aegisReq.Params.ExtraParams["reference_images"]; refImagesVal != nil {
				if refImages, ok := refImagesVal.([]ReferenceImage); ok && refImages != nil {
					delete(request.ExtraParams, "reference_images")
					request.ReferenceImages = refImages
				} else if data, err := sonic.Marshal(refImagesVal); err == nil {
					var refImages []ReferenceImage
					if sonic.Unmarshal(data, &refImages) == nil {
						delete(request.ExtraParams, "reference_images")
						request.ReferenceImages = refImages
					}
				}
			}

			// add content moderation
			if isRunwayVeoModel(aegisReq.Model) {
				if cmVal := aegisReq.Params.ExtraParams["content_moderation"]; cmVal != nil {
					if cm, ok := cmVal.(*ContentModeration); ok && cm != nil {
						delete(request.ExtraParams, "content_moderation")
						request.ContentModeration = cm
					} else if data, err := sonic.Marshal(cmVal); err == nil {
						var cm ContentModeration
						if sonic.Unmarshal(data, &cm) == nil {
							delete(request.ExtraParams, "content_moderation")
							request.ContentModeration = &cm
						}
					}
				}
			}
		}
	}

	return request, nil
}

// ToAegisVideoGenerationResponse converts Runway task details to Aegis video generation response format.
func ToAegisVideoGenerationResponse(taskDetails *RunwayTaskDetailsResponse) (*schemas.AegisVideoGenerationResponse, *schemas.AegisError) {
	if taskDetails == nil {
		return nil, providerUtils.NewAegisOperationError("task details is nil", nil, schemas.Runway)
	}

	response := &schemas.AegisVideoGenerationResponse{
		ID:        taskDetails.ID,
		Object:    "video",
		CreatedAt: time.Now().Unix(),
	}

	// Map Runway task status to Aegis video status
	switch taskDetails.Status {
	case RunwayTaskStatusPending, RunwayTaskStatusThrottled:
		response.Status = schemas.VideoStatusQueued
	case RunwayTaskStatusRunning:
		response.Status = schemas.VideoStatusInProgress
	case RunwayTaskStatusSucceeded:
		response.Status = schemas.VideoStatusCompleted
	case RunwayTaskStatusFailed, RunwayTaskStatusCancelled:
		response.Status = schemas.VideoStatusFailed
		// Set error message for failed tasks
		errorMsg := fmt.Sprintf("Task %s", taskDetails.Status)
		response.Error = &schemas.VideoCreateError{
			Code:    string(taskDetails.Status),
			Message: errorMsg,
		}
	default:
		response.Status = schemas.VideoStatusQueued
	}

	if len(taskDetails.Output) > 0 {
		response.Videos = make([]schemas.VideoOutput, len(taskDetails.Output))
		for i, url := range taskDetails.Output {
			response.Videos[i] = schemas.VideoOutput{
				Type:        schemas.VideoOutputTypeURL,
				URL:         schemas.Ptr(url),
				ContentType: "video/mp4",
			}
		}
	}

	// Parse created_at timestamp if available
	if taskDetails.CreatedAt != "" {
		if t, err := time.Parse(time.RFC3339, taskDetails.CreatedAt); err == nil {
			response.CreatedAt = t.Unix()
		}
	}

	return response, nil
}
