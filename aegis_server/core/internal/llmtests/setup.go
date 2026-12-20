// Package llmtests provides comprehensive test utilities and configurations for the Aegis system.
// It includes comprehensive test implementations covering all major AI provider scenarios,
// including text completion, chat, tool calling, image processing, and end-to-end workflows.
package llmtests

import (
	"context"
	"time"

	aegis "github.com/aegis-ai/ai-security/core"
	"github.com/aegis-ai/ai-security/core/schemas"
)

// Constants for test configuration
const (
	// TestTimeout defines the maximum duration for comprehensive tests
	// Set to 20 minutes to allow for complex multi-step operations
	TestTimeout = 20 * time.Minute
)

// getAegis initializes and returns a Aegis instance for comprehensive testing.
// It sets up the comprehensive test account, plugin, and logger configuration.
//
// Environment variables are expected to be set by the system or test runner before calling this function.
// The account configuration will read API keys and settings from these environment variables.
//
// Returns:
//   - *aegis.Aegis: A configured Aegis instance ready for comprehensive testing
//   - error: Any error that occurred during Aegis initialization
//
// The function:
//  1. Creates a comprehensive test account instance
//  2. Configures Aegis with the account and default logger
func getAegis(ctx context.Context) (*aegis.Aegis, error) {
	account := ComprehensiveTestAccount{}

	// Initialize Aegis
	b, err := aegis.Init(ctx, schemas.AegisConfig{
		Account: &account,
		Logger:  aegis.NewDefaultLogger(schemas.LogLevelDebug),
	})
	if err != nil {
		return nil, err
	}

	return b, nil
}

// SetupTest initializes a test environment with timeout context
func SetupTest() (*aegis.Aegis, context.Context, context.CancelFunc, error) {
	ctx, cancel := context.WithTimeout(context.Background(), TestTimeout)
	client, err := getAegis(ctx)
	if err != nil {
		cancel()
		return nil, nil, nil, err
	}

	return client, ctx, cancel, nil
}
