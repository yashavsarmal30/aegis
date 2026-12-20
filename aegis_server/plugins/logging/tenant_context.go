package logging

import (
	"context"
	"strings"

	"github.com/aegis-ai/ai-security/core/schemas"
	"github.com/aegis-ai/ai-security/framework/logstore"
)

func asyncLoggingContext(ctx context.Context) context.Context {
	asyncCtx := context.Background()
	if ctx == nil {
		return asyncCtx
	}

	if tenantID := tenantIDFromContext(ctx); tenantID != "" {
		asyncCtx = context.WithValue(asyncCtx, schemas.AegisContextKeyTenantID, tenantID)
	}
	if workspaceID := workspaceIDFromContext(ctx); workspaceID != "" {
		asyncCtx = context.WithValue(asyncCtx, schemas.AegisContextKeyWorkspaceID, workspaceID)
	}
	if userID := userIDFromContext(ctx); userID != "" {
		asyncCtx = context.WithValue(asyncCtx, schemas.AegisContextKeyUserID, userID)
	}

	return asyncCtx
}

func applyTenantIDToLog(ctx context.Context, entry *logstore.Log) {
	if entry == nil {
		return
	}
	if entry.TenantID == "" {
		entry.TenantID = tenantIDFromContext(ctx)
	}
	// Stamp the workspace at write-time so list/histogram queries can
	// segment by workspace. Inference requests carry the active workspace
	// either via the resolving virtual key (governance plugin sets it on
	// the aegis context) or via the workspace API key auth path.
	if entry.WorkspaceID == nil {
		if workspaceID := workspaceIDFromContext(ctx); workspaceID != "" {
			entry.WorkspaceID = &workspaceID
		}
	}
}

func applyTenantIDToMCPLog(ctx context.Context, entry *logstore.MCPToolLog) {
	if entry == nil {
		return
	}
	if entry.TenantID == "" {
		entry.TenantID = tenantIDFromContext(ctx)
	}
	if entry.WorkspaceID == nil {
		if workspaceID := workspaceIDFromContext(ctx); workspaceID != "" {
			entry.WorkspaceID = &workspaceID
		}
	}
}

func tenantIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	return stringValue(ctx.Value(schemas.AegisContextKeyTenantID))
}

func workspaceIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	return stringValue(ctx.Value(schemas.AegisContextKeyWorkspaceID))
}

func userIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	return stringValue(ctx.Value(schemas.AegisContextKeyUserID))
}

func stringValue(value any) string {
	if raw, ok := value.(string); ok {
		return strings.TrimSpace(raw)
	}
	return ""
}
