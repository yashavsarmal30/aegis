package elevenlabs

var (
	// Maps provider-specific finish reasons to Aegis format
	aegisToElevenlabsSpeechFormat = map[string]string{
		"":     "mp3_44100_128",
		"mp3":  "mp3_44100_128",
		"opus": "opus_48000_128",
		"wav":  "pcm_44100",
		"pcm":  "pcm_44100",
	}

	// Maps Aegis finish reasons to provider-specific format
	elevenlabsSpeechFormatToAegis = map[string]string{
		"mp3_44100_128":  "mp3",
		"opus_48000_128": "opus",
		"pcm_44100":      "wav",
	}
)

// ConvertAegisSpeechFormatToElevenlabs converts Aegis speech format to Elevenlabs format
func ConvertAegisSpeechFormatToElevenlabs(format string) string {
	if elevenlabsFormat, ok := aegisToElevenlabsSpeechFormat[format]; ok {
		return elevenlabsFormat
	}
	return format
}

// ConvertElevenlabsSpeechFormatToAegis converts Elevenlabs speech format to Aegis format
func ConvertElevenlabsSpeechFormatToAegis(format string) string {
	if aegisFormat, ok := elevenlabsSpeechFormatToAegis[format]; ok {
		return aegisFormat
	}
	return format
}
