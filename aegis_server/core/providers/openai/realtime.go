package openai

import (
	"encoding/json"
	"fmt"
	"net/url"
	"strings"

	"github.com/aegis-ai/ai-security/core/schemas"
)

// SupportsRealtimeAPI returns true since OpenAI natively supports the Realtime API.
func (provider *OpenAIProvider) SupportsRealtimeAPI() bool {
	return true
}

// RealtimeWebSocketURL returns the WSS URL for the OpenAI Realtime API.
// Format: wss://api.openai.com/v1/realtime?model=<model>
func (provider *OpenAIProvider) RealtimeWebSocketURL(key schemas.Key, model string) string {
	base := provider.networkConfig.BaseURL
	base = strings.Replace(base, "https://", "wss://", 1)
	base = strings.Replace(base, "http://", "ws://", 1)
	return base + "/v1/realtime?model=" + url.QueryEscape(model)
}

// RealtimeHeaders returns the headers required for the OpenAI Realtime WebSocket connection.
func (provider *OpenAIProvider) RealtimeHeaders(key schemas.Key) map[string]string {
	headers := map[string]string{
		"Authorization": "Bearer " + key.Value.GetValue(),
		"OpenAI-Beta":   "realtime=v1",
	}
	for k, v := range provider.networkConfig.ExtraHeaders {
		headers[k] = v
	}
	return headers
}

// openAIRealtimeEvent is the raw shape of an OpenAI Realtime protocol event.
type openAIRealtimeEvent struct {
	Type         string          `json:"type"`
	EventID      string          `json:"event_id,omitempty"`
	Session      json.RawMessage `json:"session,omitempty"`
	Conversation json.RawMessage `json:"conversation,omitempty"`
	Item         json.RawMessage `json:"item,omitempty"`
	Response     json.RawMessage `json:"response,omitempty"`
	Delta        string          `json:"delta,omitempty"`
	Audio        string          `json:"audio,omitempty"`
	Transcript   string          `json:"transcript,omitempty"`
	Text         string          `json:"text,omitempty"`
	Error        json.RawMessage `json:"error,omitempty"`
	ItemID       string          `json:"item_id,omitempty"`
	OutputIndex  int             `json:"output_index,omitempty"`
	ContentIndex int             `json:"content_index,omitempty"`
	ResponseID   string          `json:"response_id,omitempty"`

	PreviousItemID string `json:"previous_item_id,omitempty"`
}

// openAIRealtimeSession is the session object within an OpenAI Realtime event.
type openAIRealtimeSession struct {
	ID               string          `json:"id,omitempty"`
	Model            string          `json:"model,omitempty"`
	Modalities       []string        `json:"modalities,omitempty"`
	Instructions     string          `json:"instructions,omitempty"`
	Voice            string          `json:"voice,omitempty"`
	Temperature      *float64        `json:"temperature,omitempty"`
	MaxOutputTokens  json.RawMessage `json:"max_output_tokens,omitempty"`
	TurnDetection    json.RawMessage `json:"turn_detection,omitempty"`
	InputAudioFormat string          `json:"input_audio_format,omitempty"`
	OutputAudioType  string          `json:"output_audio_type,omitempty"`
	Tools            json.RawMessage `json:"tools,omitempty"`
}

// openAIRealtimeItem is the item object within an OpenAI Realtime event.
type openAIRealtimeItem struct {
	ID        string          `json:"id,omitempty"`
	Type      string          `json:"type,omitempty"`
	Role      string          `json:"role,omitempty"`
	Status    string          `json:"status,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
	Name      string          `json:"name,omitempty"`
	CallID    string          `json:"call_id,omitempty"`
	Arguments string          `json:"arguments,omitempty"`
	Output    string          `json:"output,omitempty"`
}

// openAIRealtimeError is the error object within an OpenAI Realtime event.
type openAIRealtimeError struct {
	Type    string `json:"type,omitempty"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
	Param   string `json:"param,omitempty"`
}

// ToAegisRealtimeEvent converts an OpenAI Realtime event (raw JSON) to the unified Aegis format.
func (provider *OpenAIProvider) ToAegisRealtimeEvent(providerEvent json.RawMessage) (*schemas.AegisRealtimeEvent, error) {
	var raw openAIRealtimeEvent
	if err := json.Unmarshal(providerEvent, &raw); err != nil {
		return nil, fmt.Errorf("failed to unmarshal OpenAI realtime event: %w", err)
	}

	event := &schemas.AegisRealtimeEvent{
		Type:    schemas.RealtimeEventType(raw.Type),
		EventID: raw.EventID,
		RawData: providerEvent,
	}

	switch {
	case raw.Session != nil:
		var sess openAIRealtimeSession
		if err := json.Unmarshal(raw.Session, &sess); err == nil {
			event.Session = &schemas.RealtimeSession{
				ID:               sess.ID,
				Model:            sess.Model,
				Modalities:       sess.Modalities,
				Instructions:     sess.Instructions,
				Voice:            sess.Voice,
				Temperature:      sess.Temperature,
				MaxOutputTokens:  sess.MaxOutputTokens,
				TurnDetection:    sess.TurnDetection,
				InputAudioFormat: sess.InputAudioFormat,
				OutputAudioType:  sess.OutputAudioType,
				Tools:            sess.Tools,
			}
		}

	case raw.Item != nil:
		var item openAIRealtimeItem
		if err := json.Unmarshal(raw.Item, &item); err == nil {
			event.Item = &schemas.RealtimeItem{
				ID:        item.ID,
				Type:      item.Type,
				Role:      item.Role,
				Status:    item.Status,
				Content:   item.Content,
				Name:      item.Name,
				CallID:    item.CallID,
				Arguments: item.Arguments,
				Output:    item.Output,
			}
		}

	case raw.Error != nil:
		var rtErr openAIRealtimeError
		if err := json.Unmarshal(raw.Error, &rtErr); err == nil {
			event.Error = &schemas.RealtimeError{
				Type:    rtErr.Type,
				Code:    rtErr.Code,
				Message: rtErr.Message,
				Param:   rtErr.Param,
			}
		}
	}

	if isRealtimeDeltaEvent(raw.Type) {
		event.Delta = &schemas.RealtimeDelta{
			Text:       raw.Text,
			Audio:      raw.Audio,
			Transcript: raw.Transcript,
			ItemID:     raw.ItemID,
			OutputIdx:  &raw.OutputIndex,
			ContentIdx: &raw.ContentIndex,
			ResponseID: raw.ResponseID,
		}
		if raw.Delta != "" {
			if event.Delta.Text == "" {
				event.Delta.Text = raw.Delta
			}
		}
	}

	return event, nil
}

// ToProviderRealtimeEvent converts a unified Aegis Realtime event back to OpenAI's native JSON.
func (provider *OpenAIProvider) ToProviderRealtimeEvent(aegisEvent *schemas.AegisRealtimeEvent) (json.RawMessage, error) {
	if aegisEvent.RawData != nil {
		return aegisEvent.RawData, nil
	}

	out := map[string]interface{}{
		"type": string(aegisEvent.Type),
	}
	if aegisEvent.EventID != "" {
		out["event_id"] = aegisEvent.EventID
	}

	if aegisEvent.Session != nil {
		sess := map[string]interface{}{}
		if aegisEvent.Session.Model != "" {
			sess["model"] = aegisEvent.Session.Model
		}
		if len(aegisEvent.Session.Modalities) > 0 {
			sess["modalities"] = aegisEvent.Session.Modalities
		}
		if aegisEvent.Session.Instructions != "" {
			sess["instructions"] = aegisEvent.Session.Instructions
		}
		if aegisEvent.Session.Voice != "" {
			sess["voice"] = aegisEvent.Session.Voice
		}
		if aegisEvent.Session.Temperature != nil {
			sess["temperature"] = *aegisEvent.Session.Temperature
		}
		if aegisEvent.Session.MaxOutputTokens != nil {
			sess["max_output_tokens"] = aegisEvent.Session.MaxOutputTokens
		}
		if aegisEvent.Session.TurnDetection != nil {
			sess["turn_detection"] = aegisEvent.Session.TurnDetection
		}
		if aegisEvent.Session.InputAudioFormat != "" {
			sess["input_audio_format"] = aegisEvent.Session.InputAudioFormat
		}
		if aegisEvent.Session.OutputAudioType != "" {
			sess["output_audio_type"] = aegisEvent.Session.OutputAudioType
		}
		if aegisEvent.Session.Tools != nil {
			sess["tools"] = aegisEvent.Session.Tools
		}
		out["session"] = sess
	}

	if aegisEvent.Item != nil {
		item := map[string]interface{}{
			"type": aegisEvent.Item.Type,
		}
		if aegisEvent.Item.ID != "" {
			item["id"] = aegisEvent.Item.ID
		}
		if aegisEvent.Item.Role != "" {
			item["role"] = aegisEvent.Item.Role
		}
		if aegisEvent.Item.Content != nil {
			item["content"] = aegisEvent.Item.Content
		}
		if aegisEvent.Item.Name != "" {
			item["name"] = aegisEvent.Item.Name
		}
		if aegisEvent.Item.CallID != "" {
			item["call_id"] = aegisEvent.Item.CallID
		}
		if aegisEvent.Item.Arguments != "" {
			item["arguments"] = aegisEvent.Item.Arguments
		}
		if aegisEvent.Item.Output != "" {
			item["output"] = aegisEvent.Item.Output
		}
		out["item"] = item
	}

	if aegisEvent.Delta != nil {
		if aegisEvent.Delta.Text != "" {
			out["delta"] = aegisEvent.Delta.Text
		}
		if aegisEvent.Delta.Audio != "" {
			out["audio"] = aegisEvent.Delta.Audio
		}
		if aegisEvent.Delta.Transcript != "" {
			out["transcript"] = aegisEvent.Delta.Transcript
		}
		if aegisEvent.Delta.ItemID != "" {
			out["item_id"] = aegisEvent.Delta.ItemID
		}
		if aegisEvent.Delta.OutputIdx != nil {
			out["output_index"] = *aegisEvent.Delta.OutputIdx
		}
		if aegisEvent.Delta.ContentIdx != nil {
			out["content_index"] = *aegisEvent.Delta.ContentIdx
		}
		if aegisEvent.Delta.ResponseID != "" {
			out["response_id"] = aegisEvent.Delta.ResponseID
		}
	}

	return json.Marshal(out)
}

func isRealtimeDeltaEvent(eventType string) bool {
	switch eventType {
	case "response.text.delta",
		"response.audio.delta",
		"response.audio_transcript.delta",
		"conversation.item.input_audio_transcription.delta":
		return true
	}
	return false
}
