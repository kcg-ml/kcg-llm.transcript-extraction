package directions

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// ResearchItemFileName is the itemized report: 1 block per research item, with
// its reason, its causal claim, what should be tested, and the messages that
// carry it.
const ResearchItemFileName = "research-items.txt"

// The 4 fields that name a research direction, in the order the report lists
// them.
var researchItemFieldNameList = []string{"topics", "open", "experiments", "suggestions"}

// companionFieldNameList holds the fields the report quotes beside an item.
//
// A reason, a causal pair, a test, and an open question make an item
// actionable, so each item carries the ones that share its words.
var companionFieldNameList = []string{"reasons", "causal", "experiments", "suggestions", "open"}

// The caps of 1 rendered block.
const (
	ItemQuoteCharCap      = 700
	ItemCompanionCharCap  = 400
	ItemCompanionCountCap = 4
	ItemContextLineCap    = 2
)

// contentWordPattern matches the content words of a text.
//
// A word of 4 letters or more carries the subject; a shorter word carries
// grammar, so it cannot ground an item.
var contentWordPattern = regexp.MustCompile(`[a-z0-9]{4,}`)

// ItemCompanionRecord is 1 quoted entry of another field of the same window.
type ItemCompanionRecord struct {
	FieldName      string
	EntryText      string
	MessageKey     string
	WordMatchCount int
}

// ResearchItemRecord is 1 self-contained block of the itemized report.
type ResearchItemRecord struct {
	ItemIndex           int
	FieldName           string
	EntryText           string
	WindowId            string
	Month               string
	CarrierMessageKey   string
	CarrierFromText     string
	CarrierQuoteText    string
	WordMatchCount      int
	ItemWordCount       int
	BeforeLineText      string
	AfterLineText       string
	CompanionRecordList []ItemCompanionRecord
}

// GroundedNoteOf states how the item is grounded in its carrier message.
func GroundedNoteOf(itemRecord ResearchItemRecord) string {
	if itemRecord.CarrierMessageKey == "" {
		return "none: no message of the window shares a word with the item"
	}
	shareText := fmt.Sprintf("%d of %d content words",
		itemRecord.WordMatchCount, itemRecord.ItemWordCount)
	if itemRecord.WordMatchCount >= 2 {
		return "yes: " + shareText
	}
	return "weak: " + shareText
}

// RunResearchItems writes reports/research-items.txt.
//
// Each block is self-contained: it holds the item, its reason, its causal pair,
// what should be tested, the verbatim message that carries it with its key, and
// the 2 messages around that message.
func RunResearchItems(projectFolderPath string) error {
	inputTables, readError := readReportInputTables(projectFolderPath)
	if readError != nil {
		return readError
	}
	windowRowByWindowId := make(map[string]map[string]string, len(inputTables.WindowRowList))
	for _, windowRow := range inputTables.WindowRowList {
		windowRowByWindowId[windowRow["window_id"]] = windowRow
	}
	messageIndexByKey := make(map[string]int, len(inputTables.MessageRowList))
	for messageIndex, messageRow := range inputTables.MessageRowList {
		messageIndexByKey[messageRow["message_key"]] = messageIndex
	}
	// A row whose window is missing cannot show its context, so the stage stops.
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if _, windowFound := windowRowByWindowId[summaryItemRow["window_id"]]; !windowFound {
			return fmt.Errorf("data/summary_items.csv window_id %s of field %s has no row in data/windows.csv",
				summaryItemRow["window_id"], summaryItemRow["field"])
		}
	}

	companionRowListByWindowId := buildCompanionRowListByWindowId(inputTables.SummaryItemRowList)

	researchItemRecordList := make([]ResearchItemRecord, 0, 8192)
	itemIndex := 0
	for _, fieldName := range researchItemFieldNameList {
		for _, summaryItemRow := range inputTables.SummaryItemRowList {
			if summaryItemRow["field"] != fieldName {
				continue
			}
			entryText := strings.TrimSpace(summaryItemRow["item"])
			if entryText == "" {
				continue
			}
			itemIndex++
			researchItemRecordList = append(researchItemRecordList,
				buildResearchItemRecord(itemIndex, fieldName, entryText, summaryItemRow,
					windowRowByWindowId, messageIndexByKey, companionRowListByWindowId,
					inputTables.MessageRowList))
		}
	}

	reportText := renderResearchItemText(researchItemRecordList)
	reportFolderPath := filepath.Join(projectFolderPath, ReportFolderName)
	if mkdirError := os.MkdirAll(reportFolderPath, 0o755); mkdirError != nil {
		return fmt.Errorf("cannot create %s: %w", reportFolderPath, mkdirError)
	}
	outputPath := filepath.Join(reportFolderPath, ResearchItemFileName)
	if writeError := os.WriteFile(outputPath, []byte(reportText), 0o644); writeError != nil {
		return fmt.Errorf("cannot write %s: %w", outputPath, writeError)
	}

	groundedCount, weakCount, ungroundedCount := countGrounding(researchItemRecordList)
	fmt.Printf("wrote %s: %d items  grounded %d, weak %d, ungrounded %d\n",
		ResearchItemFileName, len(researchItemRecordList), groundedCount, weakCount,
		ungroundedCount)
	return nil
}

// buildResearchItemRecord fills 1 block.
func buildResearchItemRecord(itemIndex int, fieldName string, entryText string,
	summaryItemRow map[string]string, windowRowByWindowId map[string]map[string]string,
	messageIndexByKey map[string]int,
	companionRowListByWindowId map[string]map[string][]map[string]string,
	messageRowList []map[string]string) ResearchItemRecord {
	windowId := summaryItemRow["window_id"]
	windowRow := windowRowByWindowId[windowId]
	windowMessageRowList := messageRowListOfWindow(messageRowList, messageIndexByKey, windowRow)
	itemWordSet := contentWordSetOf(entryText)
	carrierMessageRow, wordMatchCount := bestMessageRowOf(itemWordSet, windowMessageRowList)
	researchItemRecord := ResearchItemRecord{
		ItemIndex:         itemIndex,
		FieldName:         fieldName,
		EntryText:         entryText,
		WindowId:          windowId,
		Month:             summaryItemRow["month"],
		WordMatchCount:    wordMatchCount,
		ItemWordCount:     len(itemWordSet),
		CarrierMessageKey: carrierMessageRow["message_key"],
		CarrierFromText:   carrierMessageRow["from"],
		CarrierQuoteText:  quoteTextOf(carrierMessageRow["text"], ItemQuoteCharCap),
	}
	carrierIndex := messageIndexOfKey(carrierMessageRow["message_key"], windowMessageRowList)
	if carrierIndex > 0 {
		researchItemRecord.BeforeLineText = contextLineTextOf(
			windowMessageRowList[carrierIndex-1])
	}
	if carrierIndex >= 0 && carrierIndex < len(windowMessageRowList)-1 {
		researchItemRecord.AfterLineText = contextLineTextOf(
			windowMessageRowList[carrierIndex+1])
	}
	researchItemRecord.CompanionRecordList = buildItemCompanionRecordList(fieldName,
		itemWordSet, companionRowListByWindowId[windowId], windowMessageRowList)
	return researchItemRecord
}

// buildCompanionRowListByWindowId groups the summary rows by window and field.
func buildCompanionRowListByWindowId(summaryItemRowList []map[string]string) map[string]map[string][]map[string]string {
	companionRowListByWindowId := make(map[string]map[string][]map[string]string, 1400)
	for _, summaryItemRow := range summaryItemRowList {
		windowId := summaryItemRow["window_id"]
		if companionRowListByWindowId[windowId] == nil {
			companionRowListByWindowId[windowId] = make(map[string][]map[string]string, 14)
		}
		fieldName := summaryItemRow["field"]
		companionRowListByWindowId[windowId][fieldName] = append(
			companionRowListByWindowId[windowId][fieldName], summaryItemRow)
	}
	return companionRowListByWindowId
}

// buildItemCompanionRecordList returns the entries of the same window that share
// the most words with the item.
func buildItemCompanionRecordList(fieldName string, itemWordSet map[string]bool,
	companionRowListByField map[string][]map[string]string,
	windowMessageRowList []map[string]string) []ItemCompanionRecord {
	candidateRecordList := make([]ItemCompanionRecord, 0, 32)
	for _, companionFieldName := range companionFieldNameList {
		if companionFieldName == fieldName {
			continue
		}
		for _, companionRow := range companionRowListByField[companionFieldName] {
			entryText := strings.TrimSpace(companionRow["item"])
			if entryText == "" {
				continue
			}
			wordMatchCount := sharedWordCountOf(itemWordSet, contentWordSetOf(entryText))
			if wordMatchCount == 0 {
				continue
			}
			// The companion is grounded the same way as the item: by the
			// message id its text appends, else by the message that shares its
			// words.
			companionMessageKey := ""
			if idMatch := entryMessageIdPattern.FindStringSubmatch(entryText); idMatch != nil {
				if messageRow, messageFound := messageRowOfMessageId(idMatch[1],
					windowMessageRowList); messageFound {
					companionMessageKey = messageRow["message_key"]
				}
			}
			if companionMessageKey == "" {
				companionMessageRow, _ := bestMessageRowOf(contentWordSetOf(entryText),
					windowMessageRowList)
				companionMessageKey = companionMessageRow["message_key"]
			}
			candidateRecordList = append(candidateRecordList, ItemCompanionRecord{
				FieldName:      companionFieldName,
				EntryText:      entryText,
				MessageKey:     companionMessageKey,
				WordMatchCount: wordMatchCount,
			})
		}
	}
	sort.SliceStable(candidateRecordList, func(leftIndex, rightIndex int) bool {
		if candidateRecordList[leftIndex].WordMatchCount != candidateRecordList[rightIndex].WordMatchCount {
			return candidateRecordList[leftIndex].WordMatchCount >
				candidateRecordList[rightIndex].WordMatchCount
		}
		return candidateRecordList[leftIndex].FieldName < candidateRecordList[rightIndex].FieldName
	})
	if len(candidateRecordList) > ItemCompanionCountCap {
		candidateRecordList = candidateRecordList[:ItemCompanionCountCap]
	}
	return candidateRecordList
}

// contentWordSetOf returns the content words of a text, in lower case.
func contentWordSetOf(text string) map[string]bool {
	wordSet := make(map[string]bool, 24)
	for _, wordText := range contentWordPattern.FindAllString(strings.ToLower(text), -1) {
		wordSet[wordText] = true
	}
	return wordSet
}

// sharedWordCountOf counts the words the 2 sets share.
func sharedWordCountOf(leftWordSet map[string]bool, rightWordSet map[string]bool) int {
	sharedCount := 0
	for wordText := range leftWordSet {
		if rightWordSet[wordText] {
			sharedCount++
		}
	}
	return sharedCount
}

// bestMessageRowOf returns the message of the window that shares the most words
// with the item, and the count of shared words.
func bestMessageRowOf(itemWordSet map[string]bool,
	windowMessageRowList []map[string]string) (map[string]string, int) {
	bestMessageRow := map[string]string{}
	bestWordMatchCount := -1
	for _, messageRow := range windowMessageRowList {
		wordMatchCount := sharedWordCountOf(itemWordSet,
			contentWordSetOf(messageRow["text"]))
		if wordMatchCount > bestWordMatchCount {
			bestMessageRow = messageRow
			bestWordMatchCount = wordMatchCount
		}
	}
	if bestWordMatchCount < 1 {
		// No message shares a word, so the block still shows the first message
		// of the window, and the note says the grounding is none.
		if len(windowMessageRowList) > 0 {
			return windowMessageRowList[0], 0
		}
		return map[string]string{}, 0
	}
	return bestMessageRow, bestWordMatchCount
}

// messageIndexOfKey returns the index of the message with that key, or -1.
func messageIndexOfKey(messageKey string, windowMessageRowList []map[string]string) int {
	for messageIndex, messageRow := range windowMessageRowList {
		if messageRow["message_key"] == messageKey {
			return messageIndex
		}
	}
	return -1
}

// quoteTextOf collapses the whitespace of a message and cuts it at the cap.
func quoteTextOf(messageText string, charCap int) string {
	quoteText := strings.Join(strings.Fields(messageText), " ")
	if cutText, cutFound := cutRuneSafeOf(quoteText, charCap); cutFound {
		quoteText = cutText + " ..."
	}
	return quoteText
}

// countGrounding counts the items by how well their carrier message grounds them.
func countGrounding(researchItemRecordList []ResearchItemRecord) (int, int, int) {
	groundedCount := 0
	weakCount := 0
	ungroundedCount := 0
	for _, researchItemRecord := range researchItemRecordList {
		switch {
		case researchItemRecord.CarrierMessageKey == "":
			ungroundedCount++
		case researchItemRecord.WordMatchCount >= 2:
			groundedCount++
		default:
			weakCount++
		}
	}
	return groundedCount, weakCount, ungroundedCount
}

// renderResearchItemText renders the whole report.
func renderResearchItemText(researchItemRecordList []ResearchItemRecord) string {
	textBuilder := &strings.Builder{}
	fmt.Fprintf(textBuilder, "%s -- 1 block per research item\n", ResearchItemFileName)
	fmt.Fprintf(textBuilder, "source: data/summary_items.csv, data/windows.csv, data/messages.csv\n")
	fmt.Fprintf(textBuilder, "written by: transcriptextraction research-items\n")
	fmt.Fprintf(textBuilder, "\nA block holds the item, the reason, the causal pair, what should be tested,\n")
	fmt.Fprintf(textBuilder, "and the messages that carry it. Every quoted text is copied from\n")
	fmt.Fprintf(textBuilder, "data/messages.csv or data/summary_items.csv, never written by hand.\n")
	fmt.Fprintf(textBuilder, "\nGROUNDED states how many content words (4 letters or more) of the item\n")
	fmt.Fprintf(textBuilder, "the carrier message shares. `yes` is 2 or more, `weak` is 1, and `none`\n")
	fmt.Fprintf(textBuilder, "means no message of the window shares a word, so read the QUOTE and judge.\n")

	groundedCount, weakCount, ungroundedCount := countGrounding(researchItemRecordList)
	fmt.Fprintf(textBuilder, "\n== COUNTS ==\n")
	fmt.Fprintf(textBuilder, "   items %d: grounded %d, weak %d, ungrounded %d\n",
		len(researchItemRecordList), groundedCount, weakCount, ungroundedCount)
	fieldCount := make(map[string]int, 8)
	fieldGroundedCount := make(map[string]int, 8)
	for _, researchItemRecord := range researchItemRecordList {
		fieldCount[researchItemRecord.FieldName]++
		if researchItemRecord.WordMatchCount >= 2 {
			fieldGroundedCount[researchItemRecord.FieldName]++
		}
	}
	for _, fieldName := range researchItemFieldNameList {
		fmt.Fprintf(textBuilder, "   %-12s %6d items, %6d grounded in a message\n", fieldName,
			fieldCount[fieldName], fieldGroundedCount[fieldName])
	}

	for _, researchItemRecord := range researchItemRecordList {
		fmt.Fprintf(textBuilder, "\n== ITEM %06d (%s) ==\n", researchItemRecord.ItemIndex,
			researchItemRecord.FieldName)
		fmt.Fprintf(textBuilder, "WHAT:      %s\n", researchItemRecord.EntryText)
		if len(researchItemRecord.CompanionRecordList) == 0 {
			fmt.Fprintf(textBuilder, "WHY:       (no entry of the window shares a word with this item)\n")
		}
		for _, companionFieldName := range companionFieldNameList {
			for _, companionRecord := range researchItemRecord.CompanionRecordList {
				if companionRecord.FieldName != companionFieldName {
					continue
				}
				fmt.Fprintf(textBuilder, "%-10s [%s] %s\n",
					strings.ToUpper(companionRecord.FieldName)+":", companionRecord.MessageKey,
					quoteTextOf(companionRecord.EntryText, ItemCompanionCharCap))
			}
		}
		fmt.Fprintf(textBuilder, "GROUNDED:  %s\n", GroundedNoteOf(researchItemRecord))
		fmt.Fprintf(textBuilder, "WINDOW:    %s (%s)\n", researchItemRecord.WindowId,
			researchItemRecord.Month)
		if researchItemRecord.CarrierMessageKey == "" {
			fmt.Fprintf(textBuilder, "QUOTE:     (the window holds no message)\n")
			continue
		}
		fmt.Fprintf(textBuilder, "MESSAGE:   %s\n", researchItemRecord.CarrierMessageKey)
		fmt.Fprintf(textBuilder, "QUOTE:     %s: %s\n", researchItemRecord.CarrierFromText,
			researchItemRecord.CarrierQuoteText)
		if researchItemRecord.BeforeLineText != "" {
			fmt.Fprintf(textBuilder, "BEFORE:    %s", researchItemRecord.BeforeLineText)
		}
		if researchItemRecord.AfterLineText != "" {
			fmt.Fprintf(textBuilder, "AFTER:     %s", researchItemRecord.AfterLineText)
		}
	}
	return textBuilder.String()
}
