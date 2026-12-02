package ideaprompt

import (
	"testing"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/window"
)

// TestWindowKindOf10MessagesMatchesSummary fails when the repeated window kind
// of this project and the one of the summary project disagree.
func TestWindowKindOf10MessagesMatchesSummary(t *testing.T) {
	if WindowKindOf10Messages != window.WindowKindOf10Messages {
		t.Fatalf("idea window kind %q is not the summary window kind %q",
			WindowKindOf10Messages, window.WindowKindOf10Messages)
	}
}
