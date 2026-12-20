package guardrails

import (
	"context"
	"testing"

	"github.com/aegis-ai/ai-security/core/schemas"
)

func TestValidateLiveRequestGuardrailsRejectsInlineHeaders(t *testing.T) {
	ctx := schemas.NewAegisContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.AegisContextKeyRequestHeaders, map[string]string{
		headerInputGuardrails: `[{"name":"regex_match"}]`,
	})

	if err := validateLiveRequestGuardrails(ctx); err == nil {
		t.Fatalf("expected inline request guardrails to be rejected")
	}
}

func TestValidateLiveRequestGuardrailsAllowsPlainRequests(t *testing.T) {
	ctx := schemas.NewAegisContext(context.Background(), schemas.NoDeadline)

	if err := validateLiveRequestGuardrails(ctx); err != nil {
		t.Fatalf("expected plain request to pass, got %v", err)
	}
}
