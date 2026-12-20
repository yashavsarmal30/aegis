package perplexity

import (
	schemas "github.com/aegis-ai/ai-security/core/schemas"
)

// ToPerplexityChatCompletionRequest converts a Aegis request to Perplexity chat completion request
func ToPerplexityChatCompletionRequest(aegisReq *schemas.AegisChatRequest) *PerplexityChatRequest {
	if aegisReq == nil || aegisReq.Input == nil {
		return nil
	}

	messages := aegisReq.Input
	perplexityReq := &PerplexityChatRequest{
		Model:    aegisReq.Model,
		Messages: messages,
	}

	// Map parameters if they exist
	if aegisReq.Params != nil {
		// Core parameters
		perplexityReq.MaxTokens = aegisReq.Params.MaxCompletionTokens
		perplexityReq.Temperature = aegisReq.Params.Temperature
		perplexityReq.TopP = aegisReq.Params.TopP
		perplexityReq.PresencePenalty = aegisReq.Params.PresencePenalty
		perplexityReq.FrequencyPenalty = aegisReq.Params.FrequencyPenalty
		perplexityReq.ResponseFormat = aegisReq.Params.ResponseFormat

		// Tool calling parameters
		perplexityReq.Tools = aegisReq.Params.Tools
		perplexityReq.ToolChoice = aegisReq.Params.ToolChoice
		perplexityReq.ParallelToolCalls = aegisReq.Params.ParallelToolCalls

		// Standard parameters
		perplexityReq.Stop = aegisReq.Params.Stop
		perplexityReq.LogProbs = aegisReq.Params.LogProbs
		perplexityReq.TopLogProbs = aegisReq.Params.TopLogProbs

		// Handle reasoning effort mapping
		if aegisReq.Params.Reasoning != nil && aegisReq.Params.Reasoning.Effort != nil {
			if *aegisReq.Params.Reasoning.Effort == "minimal" {
				perplexityReq.ReasoningEffort = schemas.Ptr("low")
			} else {
				perplexityReq.ReasoningEffort = aegisReq.Params.Reasoning.Effort
			}
		}

		// Handle extra parameters for Perplexity-specific fields
		if aegisReq.Params.ExtraParams != nil {
			perplexityReq.ExtraParams = aegisReq.Params.ExtraParams
			// Search-related parameters
			if searchMode, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["search_mode"]); ok {
				delete(perplexityReq.ExtraParams, "search_mode")
				perplexityReq.SearchMode = searchMode
			}

			if languagePreference, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["language_preference"]); ok {
				delete(perplexityReq.ExtraParams, "language_preference")
				perplexityReq.LanguagePreference = languagePreference
			}

			if searchDomainFilter, ok := schemas.SafeExtractStringSlice(aegisReq.Params.ExtraParams["search_domain_filter"]); ok {
				delete(perplexityReq.ExtraParams, "search_domain_filter")
				perplexityReq.SearchDomainFilter = searchDomainFilter
			}

			if returnImages, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["return_images"]); ok {
				delete(perplexityReq.ExtraParams, "return_images")
				perplexityReq.ReturnImages = returnImages
			}

			if returnRelatedQuestions, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["return_related_questions"]); ok {
				delete(perplexityReq.ExtraParams, "return_related_questions")
				perplexityReq.ReturnRelatedQuestions = returnRelatedQuestions
			}

			if searchRecencyFilter, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["search_recency_filter"]); ok {
				delete(perplexityReq.ExtraParams, "search_recency_filter")
				perplexityReq.SearchRecencyFilter = searchRecencyFilter
			}

			if searchAfterDateFilter, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["search_after_date_filter"]); ok {
				delete(perplexityReq.ExtraParams, "search_after_date_filter")
				perplexityReq.SearchAfterDateFilter = searchAfterDateFilter
			}

			if searchBeforeDateFilter, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["search_before_date_filter"]); ok {
				delete(perplexityReq.ExtraParams, "search_before_date_filter")
				perplexityReq.SearchBeforeDateFilter = searchBeforeDateFilter
			}

			if lastUpdatedAfterFilter, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["last_updated_after_filter"]); ok {
				delete(perplexityReq.ExtraParams, "last_updated_after_filter")
				perplexityReq.LastUpdatedAfterFilter = lastUpdatedAfterFilter
			}

			if lastUpdatedBeforeFilter, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["last_updated_before_filter"]); ok {
				delete(perplexityReq.ExtraParams, "last_updated_before_filter")
				perplexityReq.LastUpdatedBeforeFilter = lastUpdatedBeforeFilter
			}

			if topK, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["top_k"]); ok {
				delete(perplexityReq.ExtraParams, "top_k")
				perplexityReq.TopK = topK
			}

			if stream, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["stream"]); ok {
				delete(perplexityReq.ExtraParams, "stream")
				perplexityReq.Stream = stream
			}

			if disableSearch, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["disable_search"]); ok {
				delete(perplexityReq.ExtraParams, "disable_search")
				perplexityReq.DisableSearch = disableSearch
			}

			if enableSearchClassifier, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["enable_search_classifier"]); ok {
				delete(perplexityReq.ExtraParams, "enable_search_classifier")
				perplexityReq.EnableSearchClassifier = enableSearchClassifier
			}

			// Perplexity-specific request fields
			if numSearchResults, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["num_search_results"]); ok {
				delete(perplexityReq.ExtraParams, "num_search_results")
				perplexityReq.NumSearchResults = numSearchResults
			}

			if numImages, ok := schemas.SafeExtractIntPointer(aegisReq.Params.ExtraParams["num_images"]); ok {
				delete(perplexityReq.ExtraParams, "num_images")
				perplexityReq.NumImages = numImages
			}

			if searchLanguageFilter, ok := schemas.SafeExtractStringSlice(aegisReq.Params.ExtraParams["search_language_filter"]); ok {
				delete(perplexityReq.ExtraParams, "search_language_filter")
				perplexityReq.SearchLanguageFilter = searchLanguageFilter
			}

			if imageFormatFilter, ok := schemas.SafeExtractStringSlice(aegisReq.Params.ExtraParams["image_format_filter"]); ok {
				delete(perplexityReq.ExtraParams, "image_format_filter")
				perplexityReq.ImageFormatFilter = imageFormatFilter
			}

			if imageDomainFilter, ok := schemas.SafeExtractStringSlice(aegisReq.Params.ExtraParams["image_domain_filter"]); ok {
				delete(perplexityReq.ExtraParams, "image_domain_filter")
				perplexityReq.ImageDomainFilter = imageDomainFilter
			}

			if safeSearch, ok := schemas.SafeExtractBoolPointer(aegisReq.Params.ExtraParams["safe_search"]); ok {
				delete(perplexityReq.ExtraParams, "safe_search")
				perplexityReq.SafeSearch = safeSearch
			}

			if streamMode, ok := schemas.SafeExtractStringPointer(aegisReq.Params.ExtraParams["stream_mode"]); ok {
				delete(perplexityReq.ExtraParams, "stream_mode")
				perplexityReq.StreamMode = streamMode
			}

			// Handle web_search_options
			if webSearchOptionsParam, ok := schemas.SafeExtractFromMap(aegisReq.Params.ExtraParams, "web_search_options"); ok {
				if webSearchOptionsSlice, ok := webSearchOptionsParam.([]interface{}); ok {
					var webSearchOptions []WebSearchOption
					updatedWebSearchOptionsSlice := make([]interface{}, 0, len(webSearchOptionsSlice))
					for _, optionInterface := range webSearchOptionsSlice {
						if optionMap, ok := optionInterface.(map[string]interface{}); ok {
							option := WebSearchOption{}

							if searchContextSize, ok := schemas.SafeExtractStringPointer(optionMap["search_context_size"]); ok {
								delete(optionMap, "search_context_size")
								option.SearchContextSize = searchContextSize
							}

							if imageResultsEnhancedRelevance, ok := schemas.SafeExtractBoolPointer(optionMap["image_results_enhanced_relevance"]); ok {
								delete(optionMap, "image_results_enhanced_relevance")
								option.ImageResultsEnhancedRelevance = imageResultsEnhancedRelevance
							}

							if searchType, ok := schemas.SafeExtractStringPointer(optionMap["search_type"]); ok {
								delete(optionMap, "search_type")
								option.SearchType = searchType
							}

							// Handle user_location
							if userLocationParam, ok := schemas.SafeExtractFromMap(optionMap, "user_location"); ok {
								if userLocationMap, ok := userLocationParam.(map[string]interface{}); ok {
									userLocation := &WebSearchOptionUserLocation{}

									if latitude, ok := schemas.SafeExtractFloat64Pointer(userLocationMap["latitude"]); ok {
										delete(userLocationMap, "latitude")
										userLocation.Latitude = latitude
									}
									if longitude, ok := schemas.SafeExtractFloat64Pointer(userLocationMap["longitude"]); ok {
										delete(userLocationMap, "longitude")
										userLocation.Longitude = longitude
									}
									if city, ok := schemas.SafeExtractStringPointer(userLocationMap["city"]); ok {
										delete(userLocationMap, "city")
										userLocation.City = city
									}
									if country, ok := schemas.SafeExtractStringPointer(userLocationMap["country"]); ok {
										delete(userLocationMap, "country")
										userLocation.Country = country
									}
									if region, ok := schemas.SafeExtractStringPointer(userLocationMap["region"]); ok {
										delete(userLocationMap, "region")
										userLocation.Region = region
									}
									if len(userLocationMap) == 0 {
										delete(optionMap, "user_location")
									} else {
										optionMap["user_location"] = userLocationMap
									}
									option.UserLocation = userLocation
								}
							}
							webSearchOptions = append(webSearchOptions, option)
							// Persist remaining custom fields from optionMap back to ExtraParams
							if len(optionMap) > 0 {
								updatedWebSearchOptionsSlice = append(updatedWebSearchOptionsSlice, optionMap)
							}
						} else {
							// Preserve non-map entries as-is
							updatedWebSearchOptionsSlice = append(updatedWebSearchOptionsSlice, optionInterface)
						}
					}
					perplexityReq.WebSearchOptions = webSearchOptions
					// Put remaining custom fields back into ExtraParams
					if len(updatedWebSearchOptionsSlice) > 0 {
						perplexityReq.ExtraParams["web_search_options"] = updatedWebSearchOptionsSlice
					} else {
						delete(perplexityReq.ExtraParams, "web_search_options")
					}
				}
			}

			// Handle media_response
			if mediaResponseParam, ok := schemas.SafeExtractFromMap(aegisReq.Params.ExtraParams, "media_response"); ok {
				if mediaResponseMap, ok := mediaResponseParam.(map[string]interface{}); ok {
					mediaResponse := &MediaResponse{}

					if overridesParam, ok := schemas.SafeExtractFromMap(mediaResponseMap, "overrides"); ok {
						if overridesMap, ok := overridesParam.(map[string]interface{}); ok {
							overrides := MediaResponseOverrides{}

							if returnVideos, ok := schemas.SafeExtractBoolPointer(overridesMap["return_videos"]); ok {
								delete(overridesMap, "return_videos")
								overrides.ReturnVideos = returnVideos
							}
							if returnImages, ok := schemas.SafeExtractBoolPointer(overridesMap["return_images"]); ok {
								delete(overridesMap, "return_images")
								overrides.ReturnImages = returnImages
							}
							// Put remaining overridesMap fields back into mediaResponseMap at correct nested location
							if len(overridesMap) > 0 {
								mediaResponseMap["overrides"] = overridesMap
							} else {
								delete(mediaResponseMap, "overrides")
							}
							mediaResponse.Overrides = overrides
						}
					}
					perplexityReq.ExtraParams["media_response"] = mediaResponseMap
					perplexityReq.MediaResponse = mediaResponse
				}
			}
		}
	}

	return perplexityReq
}

// ToAegisChatResponse converts a Perplexity chat completion response to Aegis format
func (response *PerplexityChatResponse) ToAegisChatResponse(model string) *schemas.AegisChatResponse {
	if response == nil {
		return nil
	}

	aegisResponse := &schemas.AegisChatResponse{
		ID:      response.ID,
		Model:   model,
		Object:  response.Object,
		Created: response.Created,
		ExtraFields: schemas.AegisResponseExtraFields{
			RequestType: schemas.ChatCompletionRequest,
			Provider:    schemas.Perplexity,
		},
		SearchResults: response.SearchResults,
		Videos:        response.Videos,
		Citations:     response.Citations,
	}

	// Map all response fields
	if len(response.Choices) > 0 {
		aegisResponse.Choices = response.Choices
	}

	// Convert usage information with all available fields
	if response.Usage != nil {
		usage := &schemas.AegisLLMUsage{
			PromptTokens:     response.Usage.PromptTokens,
			CompletionTokens: response.Usage.CompletionTokens,
			TotalTokens:      response.Usage.TotalTokens,
		}

		// Map Perplexity-specific usage details to CompletionTokensDetails
		completionDetails := &schemas.ChatCompletionTokensDetails{}
		hasCompletionDetails := false

		if response.Usage.CitationTokens != nil {
			completionDetails.CitationTokens = response.Usage.CitationTokens
			hasCompletionDetails = true
		}

		if response.Usage.NumSearchQueries != nil {
			completionDetails.NumSearchQueries = response.Usage.NumSearchQueries
			hasCompletionDetails = true
		}

		if response.Usage.ReasoningTokens != nil {
			completionDetails.ReasoningTokens = *response.Usage.ReasoningTokens
			hasCompletionDetails = true
		}

		if hasCompletionDetails {
			usage.CompletionTokensDetails = completionDetails
		}

		if response.Usage.Cost != nil {
			usage.Cost = response.Usage.Cost
		}

		aegisResponse.Usage = usage
	}

	return aegisResponse
}
