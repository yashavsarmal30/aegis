package semanticcache

import "github.com/aegis-ai/ai-security/core/schemas"

type pluginStage string

const (
	pluginStageCombined       pluginStage = "combined"
	pluginStageDirectGate     pluginStage = "direct_gate"
	pluginStageSemanticLookup pluginStage = "semantic_lookup"
)

const (
	DirectGatePluginName string = "semantic_cache_direct_gate"

	originalRequestHashKey         schemas.AegisContextKey = "semantic_cache_original_request_hash"
	currentRequestHashKey          schemas.AegisContextKey = "semantic_cache_current_request_hash"
	guardrailFingerprintKey        schemas.AegisContextKey = "semantic_cache_guardrail_fingerprint"
	guardrailSnapshotKey           schemas.AegisContextKey = "semantic_cache_guardrail_snapshot"
	guardrailReuseSourceCacheIDKey schemas.AegisContextKey = "semantic_cache_guardrail_source_cache_id"
	guardrailReusedKey             schemas.AegisContextKey = "semantic_cache_guardrail_reused"
)
