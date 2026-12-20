package lib

import "os"

// GetenvCompat returns the Aegis environment variable value.
func GetenvCompat(primary string, fallback string) string {
	if value := os.Getenv(primary); value != "" {
		return value
	}
	return os.Getenv(fallback)
}
