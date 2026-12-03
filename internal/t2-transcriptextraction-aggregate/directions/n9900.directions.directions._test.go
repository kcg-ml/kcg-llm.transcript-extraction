package directions

import (
	"fmt"
	"testing"
)

// TestMatchedVariantPhraseOf checks the 2 cases the variant rule must separate.
func TestMatchedVariantPhraseOf(t *testing.T) {
	caseRecordList := []struct {
		entryText    string
		wantedPhrase string
	}{
		{"use 8 heads instead of 12 in the second block", "instead of"},
		{"You need to try muon at 0.02", "you need to try"},
		{"write the summary of the month", ""},
	}
	for _, caseRecord := range caseRecordList {
		gotPhrase := matchedVariantPhraseOf(caseRecord.entryText)
		if gotPhrase != caseRecord.wantedPhrase {
			t.Fatalf("matchedVariantPhraseOf(%q) = %q, wanted %q", caseRecord.entryText,
				gotPhrase, caseRecord.wantedPhrase)
		}
	}
}

// TestMessageKeyOfEntryText checks that an entry finds the message that carries
// it, and that a rephrased entry falls back to the window key with its note.
func TestMessageKeyOfEntryText(t *testing.T) {
	messageRowList := []map[string]string{
		{"message_key": "1000015-260714", "text": "--"},
		{"message_key": "1000016-260714", "text": "Try identity matrix init"},
	}
	windowRow := map[string]string{"first_message_key": "1000015-260714"}
	gotKey, gotNote := messageKeyOfEntryText("try identity matrix init and see if it works",
		messageRowList, windowRow)
	if gotKey != "1000016-260714" || gotNote != "exact" {
		t.Fatalf("exact match gave %q (%s), wanted 1000016-260714 (exact)", gotKey, gotNote)
	}
	gotKey, gotNote = messageKeyOfEntryText("a sentence no message carries at all",
		messageRowList, windowRow)
	if gotKey != "1000015-260714" || gotNote != "window" {
		t.Fatalf("fallback gave %q (%s), wanted 1000015-260714 (window)", gotKey, gotNote)
	}
}

// TestContextTextOfWindow checks the head, the count line, and the tail of a
// window larger than the 2 caps.
func TestContextTextOfWindow(t *testing.T) {
	messageRowList := make([]map[string]string, 0, 30)
	for index := 0; index < 30; index++ {
		messageRowList = append(messageRowList, map[string]string{
			"message_key": "10000" + string(rune('0'+index%10)) + "-260714",
			"from":        "Synth",
			"text":        "message text",
		})
	}
	contextText := contextTextOfWindow(messageRowList, "")
	if len(contextText) == 0 {
		t.Fatal("contextTextOfWindow returned no text")
	}
	wantedLineList := []string{"Synth: message text", "... 10 messages between ..."}
	for _, wantedLine := range wantedLineList {
		if !containsText(contextText, wantedLine) {
			t.Fatalf("context text lacks %q", wantedLine)
		}
	}
}

// TestContextTextAroundCarrier checks that a carrier message in the middle of a
// large window brings its 5 neighbours, not the head of the window.
func TestContextTextAroundCarrier(t *testing.T) {
	messageRowList := make([]map[string]string, 0, 40)
	for index := 0; index < 40; index++ {
		messageRowList = append(messageRowList, map[string]string{
			"message_key": fmt.Sprintf("1000%02d-260714", index),
			"from":        "Synth",
			"text":        fmt.Sprintf("message %02d", index),
		})
	}
	contextText := contextTextOfWindow(messageRowList, "100020-260714")
	wantedLineList := []string{"... 15 messages before ...", "message 20", "... 14 messages after ..."}
	for _, wantedLine := range wantedLineList {
		if !containsText(contextText, wantedLine) {
			t.Fatalf("context text lacks %q; it holds:\n%s", wantedLine, contextText)
		}
	}
	if containsText(contextText, "message 00") {
		t.Fatalf("context text holds the head of the window, wanted only the carrier neighbourhood:\n%s", contextText)
	}
}

// TestCausalSplitOf checks the split of a pair and the drop of the appended id.
func TestCausalSplitOf(t *testing.T) {
	causeText, effectText := causalSplitOf("cross correlation between sparse entries -> slow down | 593115")
	if causeText != "cross correlation between sparse entries" {
		t.Fatalf("cause = %q", causeText)
	}
	if effectText != "slow down" {
		t.Fatalf("effect = %q, wanted slow down", effectText)
	}
	causeText, effectText = causalSplitOf("no arrow here")
	if causeText != "" || effectText != "" {
		t.Fatalf("a pair with no arrow gave %q and %q", causeText, effectText)
	}
}

// TestMessageRowOfMessageId checks the exact key path.
func TestMessageRowOfMessageId(t *testing.T) {
	messageRowList := []map[string]string{
		{"message_key": "593115-260219", "message_id": "593115", "text": "a"},
	}
	messageRow, found := messageRowOfMessageId("593115", messageRowList)
	if !found || messageRow["message_key"] != "593115-260219" {
		t.Fatalf("messageRowOfMessageId found=%v key=%q", found, messageRow["message_key"])
	}
	if _, found = messageRowOfMessageId("999999", messageRowList); found {
		t.Fatal("messageRowOfMessageId found an id that the window lacks")
	}
}

// containsText reports whether the text holds the wanted fragment.
func containsText(text string, wantedText string) bool {
	for index := 0; index+len(wantedText) <= len(text); index++ {
		if text[index:index+len(wantedText)] == wantedText {
			return true
		}
	}
	return false
}
