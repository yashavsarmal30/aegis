package logging

import (
	"context"
	"testing"
	"time"

	"github.com/aegis-ai/ai-security/core/schemas"
)

func TestAsyncLoggingContextCopiesTenantAndUser(t *testing.T) {
	baseCtx := context.Background()
	baseCtx = context.WithValue(baseCtx, schemas.AegisContextKeyTenantID, "tenant-123")
	baseCtx = context.WithValue(baseCtx, schemas.AegisContextKeyUserID, "user-456")

	asyncCtx := asyncLoggingContext(baseCtx)

	if got := asyncCtx.Value(schemas.AegisContextKeyTenantID); got != "tenant-123" {
		t.Fatalf("expected tenant id to be preserved, got %v", got)
	}
	if got := asyncCtx.Value(schemas.AegisContextKeyUserID); got != "user-456" {
		t.Fatalf("expected user id to be preserved, got %v", got)
	}
}

func TestBuildInitialLogEntryPreservesTenantID(t *testing.T) {
	pending := &PendingLogData{
		RequestID: "req-1",
		TenantID:  "tenant-abc",
		Timestamp: time.Now().UTC(),
		InitialData: &InitialLogData{
			Object:   "chat.completion",
			Provider: "openai",
			Model:    "gpt-4o-mini",
		},
	}

	entry := buildInitialLogEntry(pending)

	if entry.TenantID != "tenant-abc" {
		t.Fatalf("expected tenant id on initial log entry, got %q", entry.TenantID)
	}
}
