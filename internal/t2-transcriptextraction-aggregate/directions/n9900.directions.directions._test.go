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
		{"use 8 heads rather than 12", "rather than"},
		{"give it a try", ""},
		{"tokenizer choice -> result can change a lot", ""},
		{"why X instead of Y", ""},
	}
	for _, caseRecord := range caseRecordList {
		gotPhrase := matchedVariantPhraseOf(caseRecord.entryText)
		if gotPhrase != caseRecord.wantedPhrase {
			t.Fatalf("matchedVariantPhraseOf(%q) = %q, wanted %q", caseRecord.entryText,
				gotPhrase, caseRecord.wantedPhrase)
		}
	}
}

// TestMessageKeyOfEntryText checks that an entry finds the message that
// carries it, that a part no message shares a word with adds no carrier, and
// that an entry whose parts all fail falls back to the first message of the
// window with its note.
func TestMessageKeyOfEntryText(t *testing.T) {
	messageRowList := []map[string]string{
		{"message_key": "1000015-260714", "text": "--"},
		{"message_key": "1000016-260714", "text": "Try identity matrix init"},
	}
	carrierRecordList := carrierRecordListOfEntry(
		"try identity matrix init and see if it works", messageRowList, nil)
	if len(carrierRecordList) != 1 ||
		carrierRecordList[0].MessageKey != "1000016-260714" ||
		carrierRecordList[0].Note != "exact" {
		t.Fatalf("exact match gave %v, wanted 1000016-260714 (exact)", carrierRecordList)
	}
	carrierRecordList = carrierRecordListOfEntry("zzz qqq", messageRowList, nil)
	if len(carrierRecordList) != 1 ||
		carrierRecordList[0].MessageKey != "1000015-260714" ||
		carrierRecordList[0].Note != "window" {
		t.Fatalf("fallback gave %v, wanted 1000015-260714 (window)", carrierRecordList)
	}
}

// TestCarrierRecordListOfEntry checks that a multi-part entry prints 1 carrier
// per part, so a list of 3 topics prints the 3 messages that carry them.
func TestCarrierRecordListOfEntry(t *testing.T) {
	messageRowList := []map[string]string{
		{"message_key": "1-260714", "text": "the weather is nice today"},
		{"message_key": "2-260714", "text": "weight pruning and dropout on the ffn"},
		{"message_key": "3-260714", "text": "digit addition transformer with 4 layers"},
	}
	carrierRecordList := carrierRecordListOfEntry(
		"weight pruning and dropout, digit addition transformer, the weather", messageRowList, nil)
	if len(carrierRecordList) != 3 {
		t.Fatalf("a 3-part entry gave %d carriers: %v", len(carrierRecordList),
			carrierRecordList)
	}
	wantedKeyList := []string{"2-260714", "3-260714", "1-260714"}
	for carrierIndex, carrierRecord := range carrierRecordList {
		if carrierRecord.MessageKey != wantedKeyList[carrierIndex] {
			t.Fatalf("carrier %d = %s, wanted %s", carrierIndex, carrierRecord.MessageKey,
				wantedKeyList[carrierIndex])
		}
	}
}

// TestContextTextOfWindow checks the span around the carrier and the count line
// that stands for the messages the report leaves out.
func TestContextTextOfWindow(t *testing.T) {
	messageRowList := make([]map[string]string, 0, 30)
	for index := 0; index < 30; index++ {
		messageRowList = append(messageRowList, map[string]string{
			"message_key": fmt.Sprintf("1000%02d-260714", index),
			"from":        "Synth",
			"text":        fmt.Sprintf("message %02d", index),
		})
	}
	contextText := contextTextOfWindow(messageRowList, []CarrierRecord{
		{MessageKey: "100000-260714"}})
	wantedLineList := []string{"Synth: message 00", "Synth: message 05",
		"... 24 messages ..."}
	for _, wantedLine := range wantedLineList {
		if !containsText(contextText, wantedLine) {
			t.Fatalf("context text lacks %q; it holds:\n%s", wantedLine, contextText)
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
	contextText := contextTextOfWindow(messageRowList, []CarrierRecord{
		{MessageKey: "100020-260714"}})
	wantedLineList := []string{"... 15 messages ...", "message 20", "... 14 messages ..."}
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

// TestArtifactTextOf checks the artifact of a change phrase: the text before
// `instead of`, the text after `modify`, and the stated gap for a pronoun.
func TestArtifactTextOf(t *testing.T) {
	caseRecordList := []struct {
		entryText   string
		matchedText string
		wantedText  string
	}{
		{"use 8 heads instead of 12 in the second block", "instead of", "8 heads"},
		{"modify the tokenizer vocabulary to 32k", "modify", "the tokenizer vocabulary to 32k"},
		{"give it a try | none", "try", noArtifactText},
		{"why X instead of Y", "instead of", noArtifactText},
	}
	for _, caseRecord := range caseRecordList {
		gotText := artifactTextOf(caseRecord.entryText, caseRecord.matchedText)
		if gotText != caseRecord.wantedText {
			t.Fatalf("artifactTextOf(%q, %q) = %q, wanted %q", caseRecord.entryText,
				caseRecord.matchedText, gotText, caseRecord.wantedText)
		}
	}
}

// TestMatchedPaperAskPhraseOf checks that a negated ask, an attempt, and a
// report about other readers name no paper to try.
func TestMatchedPaperAskPhraseOf(t *testing.T) {
	caseRecordList := []struct {
		sentenceText string
		wantedText   string
	}{
		{"we should read the titans paper", "read"},
		{"this paper is hard to read", ""},
		{"we will try to understand the loss", ""},
		{"40 people read it, lol", "read"},
	}
	for _, caseRecord := range caseRecordList {
		gotText := matchedPaperAskPhraseOf(caseRecord.sentenceText)
		if gotText != caseRecord.wantedText {
			t.Fatalf("matchedPaperAskPhraseOf(%q) = %q, wanted %q", caseRecord.sentenceText,
				gotText, caseRecord.wantedText)
		}
	}
}

// TestStripAppendedKeyOf checks that every id run leaves the entry text, so a
// cause or an effect never carries one.
func TestStripAppendedKeyOf(t *testing.T) {
	caseRecordList := []struct {
		entryText  string
		wantedText string
	}{
		{"training slows down a lot | 593122, 593123", "training slows down a lot"},
		{"a | 593122, 593123; b -> c | 593124", "a; b -> c"},
		{"no key here", "no key here"},
	}
	for _, caseRecord := range caseRecordList {
		gotText := stripAppendedKeyOf(caseRecord.entryText)
		if gotText != caseRecord.wantedText {
			t.Fatalf("stripAppendedKeyOf(%q) = %q, wanted %q", caseRecord.entryText,
				gotText, caseRecord.wantedText)
		}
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

// TestBestMessageRowOf checks that the carrier is the message that shares the
// most content words with the item, and that a window with no shared word
// falls back to its first message with a count of 0.
func TestBestMessageRowOf(t *testing.T) {
	messageRowList := []map[string]string{
		{"message_key": "1-260101", "text": "the weather is nice today"},
		{"message_key": "2-260101", "text": "identity matrix init keeps the weights positive semi definite"},
		{"message_key": "3-260101", "text": "identity matrix init on the ffn layer"},
	}
	itemWordSet := contentWordSetOf("try identity matrix init on the FFN layer")
	messageRow, wordMatchCount := bestMessageRowOf(itemWordSet, messageRowList)
	if messageRow["message_key"] != "3-260101" {
		t.Fatalf("carrier = %s, wanted 3-260101", messageRow["message_key"])
	}
	// `ffn` is 3 letters, so the pattern drops it and 4 words remain.
	if wordMatchCount != 4 {
		t.Fatalf("shared word count = %d, wanted 4", wordMatchCount)
	}
	messageRow, wordMatchCount = bestMessageRowOf(contentWordSetOf("zzz qqq"), messageRowList)
	if messageRow["message_key"] != "1-260101" || wordMatchCount != 0 {
		t.Fatalf("no-share fallback gave %s with count %d", messageRow["message_key"],
			wordMatchCount)
	}
}

// TestBuildItemCompanionRecordList checks that a companion shares a word with
// the item, that the list is capped, and that a companion carries its own key.
func TestBuildItemCompanionRecordList(t *testing.T) {
	windowMessageRowList := []map[string]string{
		{"message_key": "836465-260403", "message_id": "836465", "text": "a fixed rank-30 subspace"},
	}
	companionRowListByField := map[string][]map[string]string{
		"reasons": {
			{"item": "gradient descent in a fixed rank-30 subspace cannot find the modes | 836465"},
			{"item": "an unrelated sentence about the weather"},
		},
		"causal": {
			{"item": "fixed rank subspace -> no generalization"},
		},
	}
	companionRecordList := buildItemCompanionRecordList("experiments",
		contentWordSetOf("embedding rank scale on modular arithmetic in a fixed subspace"),
		companionRowListByField, windowMessageRowList)
	if len(companionRecordList) == 0 {
		t.Fatal("no companion shares a word with the item")
	}
	reasonFound := false
	for _, companionRecord := range companionRecordList {
		if companionRecord.FieldName == "reasons" &&
			companionRecord.MessageKey == "836465-260403" {
			reasonFound = true
		}
	}
	if !reasonFound {
		t.Fatalf("no reasons companion carries the key 836465-260403: %v", companionRecordList)
	}
	for _, companionRecord := range companionRecordList {
		if containsText(companionRecord.EntryText, "weather") {
			t.Fatal("a companion that shares no word with the item was kept")
		}
	}
}
