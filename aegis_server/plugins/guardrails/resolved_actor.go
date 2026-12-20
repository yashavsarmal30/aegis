package guardrails

import (
	"context"
	"strings"

	aegis "github.com/aegis-ai/ai-security/core"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// resolvedActorKey holds a memoised view of every actor / governance field
// the guardrails hot path reads. The original code re-read each value via
// ctx.Value(k) on every plugin invocation - N mutex-protected map walks
// per request. Cache the typed struct on the context once per request, then
// every guardrails callsite reads via a single pointer.
const resolvedActorKey schemas.AegisContextKey = "aegis-guardrail-resolved-actor"

// resolvedActor mirrors every field the guardrails plugin needs from the
// request context. Construct via resolveActorFromContext; reuse via
// fetchResolvedActor on subsequent calls within the same request.
type resolvedActor struct {
	TenantID       string
	VirtualKeyID   string
	VirtualKeyName string
	CustomerID     string
	TeamID         string
	UserID         string
	UserRole       string
	URLPath        string
	HasGuards      bool
}

// resolveActorFromContext walks the context once, snapshots every field
// into a resolvedActor, and stashes the pointer back on the context for
// subsequent plugin reads.
func resolveActorFromContext(ctx *schemas.AegisContext) *resolvedActor {
	if ctx == nil {
		return &resolvedActor{}
	}
	if existing, ok := ctx.Value(resolvedActorKey).(*resolvedActor); ok && existing != nil {
		return existing
	}
	r := &resolvedActor{
		TenantID:       strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyTenantID)),
		VirtualKeyID:   strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyGovernanceVirtualKeyID)),
		VirtualKeyName: strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyGovernanceVirtualKeyName)),
		CustomerID:     strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyGovernanceCustomerID)),
		TeamID:         strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyGovernanceTeamID)),
		UserID:         strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyUserID)),
		UserRole:       strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyUserRole)),
		URLPath:        strings.TrimSpace(aegis.GetStringFromContext(ctx, schemas.AegisContextKeyURLPath)),
		HasGuards:      aegis.GetBoolFromContext(ctx, schemas.AegisContextKey("__bf_vk_has_guards")),
	}
	ctx.SetValue(resolvedActorKey, r)
	return r
}

// fetchResolvedActor reads the cached actor without resolving (used in
// detached contexts after the request returns). Returns an empty actor if
// the context never had one stashed (e.g. background workers).
func fetchResolvedActor(ctx context.Context) *resolvedActor {
	if ctx == nil {
		return &resolvedActor{}
	}
	if existing, ok := ctx.Value(resolvedActorKey).(*resolvedActor); ok && existing != nil {
		return existing
	}
	return &resolvedActor{}
}
