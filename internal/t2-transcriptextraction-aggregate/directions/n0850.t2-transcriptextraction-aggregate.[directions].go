package directions

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
)

// ReportFolderName is the folder under the project root that holds the 5
// reports.
const ReportFolderName = "reports"

// The 5 report file names, 1 per question a reader asks of the chat.
const (
	ReportTopicFileName   = "research-topics.txt"
	ReportTaskFileName    = "research-tasks.txt"
	ReportVariantFileName = "llm-variants.txt"
	ReportPaperFileName   = "papers-to-try.txt"
	ReportCausalFileName  = "causal-reasons.txt"
)

// The caps of the context and of the quotes of the 5 reports.
const (
	ContextHeadCount   = 10
	ContextTailCount   = 10
	ContextAroundCount = 5
	QuoteCharCap       = 700
)

// variantPhraseList holds the phrases that mark a change to an artifact that
// already exists.
var variantPhraseList = []string{
	"instead of", "you need to try", "you should try", "what if we",
	"modify", "change", "replace", "swap", "switch to", "remove", "drop",
	"try",
}

// paperAskPhraseList holds the phrases that ask a reader to read, try, or
// reproduce a paper.
var paperAskPhraseList = []string{
	"read", "try", "reproduce", "replicate", "implement", "check out",
	"look at", "worth reading",
}

// PhrasePatternRecord is 1 phrase with the word-boundary pattern that finds it.
type PhrasePatternRecord struct {
	PhraseText    string
	PhrasePattern *regexp.Regexp
}

// buildPhrasePatternRecordList compiles 1 pattern per phrase.
func buildPhrasePatternRecordList(phraseList []string) []PhrasePatternRecord {
	phrasePatternRecordList := make([]PhrasePatternRecord, 0, len(phraseList))
	for _, phrase := range phraseList {
		phrasePatternRecordList = append(phrasePatternRecordList, PhrasePatternRecord{
			PhraseText:    phrase,
			PhrasePattern: regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(phrase) + `\b`),
		})
	}
	return phrasePatternRecordList
}

var variantPhrasePatternRecordList = buildPhrasePatternRecordList(variantPhraseList)
var paperAskPhrasePatternRecordList = buildPhrasePatternRecordList(paperAskPhraseList)

// matchedVariantPhraseOf returns the change phrase the entry text carries, or
// the empty text when the entry names no change.
func matchedVariantPhraseOf(entryText string) string {
	for _, phrasePatternRecord := range variantPhrasePatternRecordList {
		if phrasePatternRecord.PhrasePattern.MatchString(entryText) {
			return phrasePatternRecord.PhraseText
		}
	}
	return ""
}

// paperNegationSuffixPattern matches the words that turn an ask phrase into a
// complaint, as in `hard to read` or `does not try`.
var paperNegationSuffixPattern = regexp.MustCompile(
	`(?i)\b(?:hard|difficult|painful|impossible|never|cannot|can't|don't|doesn't|` +
		`didn't|no need|not worth|pointless|useless|worthless)\b.{0,20}$`)

// matchedPaperAskPhraseOf returns the phrase that asks a reader to act on the
// paper, or the empty text.
//
// A phrase the chat negates, as in `hard to read`, asks for no action, so it
// does not count.
func matchedPaperAskPhraseOf(entryText string) string {
	for _, phrasePatternRecord := range paperAskPhrasePatternRecordList {
		for _, matchIndexList := range phrasePatternRecord.PhrasePattern.
			FindAllStringIndex(entryText, -1) {
			beforeStart := matchIndexList[0] - 25
			if beforeStart < 0 {
				beforeStart = 0
			}
			beforeText := strings.ToLower(entryText[beforeStart:matchIndexList[0]])
			if paperNegationSuffixPattern.MatchString(beforeText) {
				continue
			}
			return phrasePatternRecord.PhraseText
		}
	}
	return ""
}

// ReportInputTables holds the tables the stage reads.
type ReportInputTables struct {
	SummaryItemRowList []map[string]string
	WindowRowList      []map[string]string
	MessageRowList     []map[string]string
	PaperRowList       []map[string]string
}

// ReportEntryRecord is 1 entry of 1 report.
//
// Every text is copied from a table. CarrierText is the message text that
// carries the entry, and CarrierNote states how the carrier was found.
type ReportEntryRecord struct {
	EntryText      string
	NoteText       string
	WindowId       string
	Month          string
	FieldName      string
	CarrierKey     string
	CarrierNote    string
	CarrierFrom    string
	CarrierText    string
	MatchedPhrase  string
	ArtifactText   string
	IdentifierText string
	AlsoNamedCount int
	AskedByText    string
	CauseText      string
	EffectText     string
	ContextText    string
}

// ReportSectionRecord is 1 section of 1 report, with its count row.
//
// SourceCount is the count data/summary_items.csv holds for FieldName.
// PartitionComplementCount is the count of the entries of the same field that
// this section leaves to another section; it is -1 when the section holds the
// whole field.
type ReportSectionRecord struct {
	SectionTitle             string
	FieldName                string
	EntryRecordList          []ReportEntryRecord
	SourceCount              int
	PartitionComplementCount int
}

// CountFormOf returns `equal` or `part` for a section.
func CountFormOf(sectionRecord ReportSectionRecord) string {
	if sectionRecord.PartitionComplementCount < 0 {
		return "equal"
	}
	return "part"
}

// Run writes the 5 reports under reports/ at the project root.
func Run(projectFolderPath string) error {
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
	// A row whose window has no row in data/windows.csv cannot show its
	// context, so the stage stops instead of writing an entry a reader cannot
	// check.
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if _, windowFound := windowRowByWindowId[summaryItemRow["window_id"]]; !windowFound {
			return fmt.Errorf("data/summary_items.csv window_id %s of field %s has no row in data/windows.csv",
				summaryItemRow["window_id"], summaryItemRow["field"])
		}
	}
	summaryFieldCount := countFieldOfSummaryItemRowList(inputTables.SummaryItemRowList)

	reportFolderPath := filepath.Join(projectFolderPath, ReportFolderName)
	if mkdirError := os.MkdirAll(reportFolderPath, 0o755); mkdirError != nil {
		return fmt.Errorf("cannot create %s: %w", reportFolderPath, mkdirError)
	}

	topicRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "topics")
	openRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "open")
	experimentRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "experiments")
	suggestionRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "suggestions")
	causalRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "causal")
	reasonRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "reasons")

	// The suggestions field splits into the tasks and the variants, so the 2
	// counts add up to the field count.
	taskRecordList := make([]ReportEntryRecord, 0, len(suggestionRecordList))
	suggestionVariantRecordList := make([]ReportEntryRecord, 0, 512)
	for _, suggestionRecord := range suggestionRecordList {
		if matchedPhrase := matchedVariantPhraseOf(suggestionRecord.EntryText); matchedPhrase != "" {
			suggestionRecord.MatchedPhrase = matchedPhrase
			suggestionRecord.ArtifactText = artifactTextOf(suggestionRecord.EntryText,
				matchedPhrase)
			suggestionVariantRecordList = append(suggestionVariantRecordList,
				suggestionRecord)
			continue
		}
		taskRecordList = append(taskRecordList, suggestionRecord)
	}
	if len(taskRecordList)+len(suggestionVariantRecordList) != summaryFieldCount["suggestions"] {
		return fmt.Errorf("suggestions split: %d tasks + %d variants != %d suggestions",
			len(taskRecordList), len(suggestionVariantRecordList),
			summaryFieldCount["suggestions"])
	}

	paperRecordList := buildPaperFieldRecordList(inputTables, windowRowByWindowId,
		messageIndexByKey, summaryFieldCount["papers"])

	writeError := writeReportFile(projectFolderPath, ReportTopicFileName,
		"the research topics and the directions the chat leaves open",
		[]ReportSectionRecord{
			{SectionTitle: "TOPICS", FieldName: "topics", EntryRecordList: topicRecordList,
				SourceCount: summaryFieldCount["topics"], PartitionComplementCount: -1},
			{SectionTitle: "DIRECTIONS (the questions the chat leaves open)", FieldName: "open",
				EntryRecordList: openRecordList, SourceCount: summaryFieldCount["open"],
				PartitionComplementCount: -1},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportTaskFileName,
		"the planned experiments and the proposed tasks",
		[]ReportSectionRecord{
			{SectionTitle: "EXPERIMENTS", FieldName: "experiments",
				EntryRecordList: experimentRecordList,
				SourceCount:     summaryFieldCount["experiments"], PartitionComplementCount: -1},
			{SectionTitle: "TASKS (suggestions that name no change)", FieldName: "suggestions",
				EntryRecordList: taskRecordList, SourceCount: summaryFieldCount["suggestions"],
				PartitionComplementCount: len(suggestionVariantRecordList)},
		})
	if writeError != nil {
		return writeError
	}
	variantSectionRecordList := buildVariantSectionRecordList(inputTables,
		windowRowByWindowId, messageIndexByKey, summaryFieldCount,
		suggestionVariantRecordList)
	writeError = writeReportFile(projectFolderPath, ReportVariantFileName,
		"every entry that names a change to an artifact that already exists",
		variantSectionRecordList)
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportPaperFileName,
		"the papers the chat tells a reader to read, try, or reproduce",
		[]ReportSectionRecord{
			{SectionTitle: "PAPERS TO TRY", FieldName: "papers",
				EntryRecordList: paperRecordList, SourceCount: summaryFieldCount["papers"],
				PartitionComplementCount: summaryFieldCount["papers"] - len(paperRecordList)},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportCausalFileName,
		"the causal pairs and the reasons a speaker gives",
		[]ReportSectionRecord{
			{SectionTitle: "CAUSAL", FieldName: "causal", EntryRecordList: causalRecordList,
				SourceCount: summaryFieldCount["causal"], PartitionComplementCount: -1},
			{SectionTitle: "REASONS", FieldName: "reasons", EntryRecordList: reasonRecordList,
				SourceCount: summaryFieldCount["reasons"], PartitionComplementCount: -1},
		})
	if writeError != nil {
		return writeError
	}

	carrierNoteCount := countCarrierNoteOfEntryRecordList(topicRecordList, openRecordList,
		experimentRecordList, taskRecordList, suggestionVariantRecordList, paperRecordList,
		causalRecordList, reasonRecordList)
	variantCount := 0
	for _, sectionRecord := range variantSectionRecordList {
		variantCount += len(sectionRecord.EntryRecordList)
	}
	fmt.Printf("wrote 5 reports  %s/  topics %d, tasks %d, variants %d, papers %d, causal %d\n",
		ReportFolderName, len(topicRecordList), len(taskRecordList), variantCount,
		len(paperRecordList), len(causalRecordList))
	fmt.Printf("carrier notes: %s\n", carrierNoteCount)
	return nil
}

// variantScanFieldNameList holds the fields the variant report scans, in the
// order it lists them.
var variantScanFieldNameList = []string{"suggestions", "methods", "experiments",
	"causal", "reasons", "claims", "code", "results", "open", "topics", "papers",
	"models", "talks"}

// buildVariantSectionRecordList returns 1 section per field that holds variants.
func buildVariantSectionRecordList(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int,
	summaryFieldCount map[string]int,
	suggestionVariantRecordList []ReportEntryRecord) []ReportSectionRecord {
	sectionRecordList := make([]ReportSectionRecord, 0, len(variantScanFieldNameList))
	for _, fieldName := range variantScanFieldNameList {
		var variantRecordList []ReportEntryRecord
		if fieldName == "suggestions" {
			variantRecordList = suggestionVariantRecordList
		} else {
			variantRecordList = make([]ReportEntryRecord, 0, 128)
			for _, entryRecord := range entryRecordListOfField(inputTables, windowRowByWindowId,
				messageIndexByKey, fieldName) {
				matchedPhrase := matchedVariantPhraseOf(entryRecord.EntryText)
				if matchedPhrase == "" {
					continue
				}
				entryRecord.MatchedPhrase = matchedPhrase
				entryRecord.ArtifactText = artifactTextOf(entryRecord.EntryText, matchedPhrase)
				variantRecordList = append(variantRecordList, entryRecord)
			}
		}
		if len(variantRecordList) == 0 {
			continue
		}
		sectionRecordList = append(sectionRecordList, ReportSectionRecord{
			SectionTitle:    fmt.Sprintf("VARIANTS OF THE %s FIELD", strings.ToUpper(fieldName)),
			FieldName:       fieldName,
			EntryRecordList: variantRecordList, SourceCount: summaryFieldCount[fieldName],
			PartitionComplementCount: summaryFieldCount[fieldName] - len(variantRecordList)})
	}
	return sectionRecordList
}

// readReportInputTables reads the 4 tables the stage needs.
func readReportInputTables(projectFolderPath string) (ReportInputTables, error) {
	dataFolderPath := filepath.Join(projectFolderPath, "data")
	summaryItemTable, summaryItemError := table.ReadTable(
		filepath.Join(dataFolderPath, "summary_items.csv"))
	if summaryItemError != nil {
		return ReportInputTables{}, summaryItemError
	}
	windowTable, windowError := table.ReadTable(filepath.Join(dataFolderPath, "windows.csv"))
	if windowError != nil {
		return ReportInputTables{}, windowError
	}
	messageTable, messageError := table.ReadTable(filepath.Join(dataFolderPath, "messages.csv"))
	if messageError != nil {
		return ReportInputTables{}, messageError
	}
	paperTable, paperError := table.ReadTable(filepath.Join(dataFolderPath, "papers.csv"))
	if paperError != nil {
		return ReportInputTables{}, paperError
	}
	return ReportInputTables{
		SummaryItemRowList: summaryItemTable.RowList,
		WindowRowList:      windowTable.RowList,
		MessageRowList:     messageTable.RowList,
		PaperRowList:       paperTable.RowList,
	}, nil
}

// countFieldOfSummaryItemRowList counts the rows of each field.
func countFieldOfSummaryItemRowList(summaryItemRowList []map[string]string) map[string]int {
	fieldCount := make(map[string]int, 16)
	for _, summaryItemRow := range summaryItemRowList {
		fieldCount[summaryItemRow["field"]]++
	}
	return fieldCount
}

// entryRecordListOfField turns the rows of 1 field into report entries.
func entryRecordListOfField(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int,
	fieldName string) []ReportEntryRecord {
	entryRecordList := make([]ReportEntryRecord, 0, 2048)
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if summaryItemRow["field"] != fieldName {
			continue
		}
		entryText := strings.TrimSpace(summaryItemRow["item"])
		if entryText == "" {
			continue
		}
		windowId := summaryItemRow["window_id"]
		windowRow := windowRowByWindowId[windowId]
		windowMessageRowList := messageRowListOfWindow(inputTables.MessageRowList,
			messageIndexByKey, windowRow)
		carrierMessageRow, carrierNote := carrierMessageRowOfEntry(entryText,
			windowMessageRowList)
		causeText, effectText := "", ""
		if fieldName == "causal" {
			causeText, effectText = causalSplitOf(entryText)
		}
		entryRecordList = append(entryRecordList, ReportEntryRecord{
			EntryText:   entryText,
			WindowId:    windowId,
			Month:       summaryItemRow["month"],
			FieldName:   fieldName,
			CarrierKey:  carrierMessageRow["message_key"],
			CarrierNote: carrierNote,
			CarrierFrom: carrierMessageRow["from"],
			CarrierText: quoteTextOf(carrierMessageRow["text"], QuoteCharCap),
			CauseText:   causeText,
			EffectText:  effectText,
			ContextText: contextTextOfWindow(windowMessageRowList,
				carrierMessageRow["message_key"]),
		})
	}
	sort.SliceStable(entryRecordList, func(leftIndex, rightIndex int) bool {
		if entryRecordList[leftIndex].CarrierKey != entryRecordList[rightIndex].CarrierKey {
			return entryRecordList[leftIndex].CarrierKey < entryRecordList[rightIndex].CarrierKey
		}
		return entryRecordList[leftIndex].EntryText < entryRecordList[rightIndex].EntryText
	})
	return entryRecordList
}

// carrierMessageRowOfEntry returns the message of the window that carries the
// entry, with the note that states how it was found.
//
// The order is: the message id the entry appends, the message the entry starts
// with, the message that holds the entry's first 40 characters, the message
// that shares the most content words, then the first message of the window.
func carrierMessageRowOfEntry(entryText string,
	windowMessageRowList []map[string]string) (map[string]string, string) {
	if idMatch := entryMessageIdPattern.FindStringSubmatch(entryText); idMatch != nil {
		if messageRow, messageFound := messageRowOfMessageId(idMatch[1],
			windowMessageRowList); messageFound {
			return messageRow, "id"
		}
	}
	lowerEntryText := strings.ToLower(entryText)
	for _, messageRow := range windowMessageRowList {
		lowerMessageText := strings.ToLower(strings.TrimSpace(messageRow["text"]))
		if len(lowerMessageText) >= 12 && strings.HasPrefix(lowerEntryText, lowerMessageText) {
			return messageRow, "exact"
		}
	}
	probeText := lowerEntryText
	if len(probeText) > 40 {
		probeText = probeText[:40]
	}
	for _, messageRow := range windowMessageRowList {
		if strings.Contains(strings.ToLower(messageRow["text"]), probeText) {
			return messageRow, "exact"
		}
	}
	entryWordSet := contentWordSetOf(entryText)
	bestMessageRow := map[string]string{}
	bestWordMatchCount := 0
	for _, messageRow := range windowMessageRowList {
		wordMatchCount := sharedWordCountOf(entryWordSet,
			contentWordSetOf(messageRow["text"]))
		if wordMatchCount > bestWordMatchCount {
			bestMessageRow = messageRow
			bestWordMatchCount = wordMatchCount
		}
	}
	if bestWordMatchCount >= 2 {
		return bestMessageRow, fmt.Sprintf("words %d", bestWordMatchCount)
	}
	if bestWordMatchCount == 1 {
		return bestMessageRow, "weak 1"
	}
	if len(windowMessageRowList) > 0 {
		return windowMessageRowList[0], "window"
	}
	return map[string]string{}, "none"
}

// messageRowListOfWindow returns the messages of 1 window in chat order.
func messageRowListOfWindow(messageRowList []map[string]string, messageIndexByKey map[string]int,
	windowRow map[string]string) []map[string]string {
	firstIndex, firstFound := messageIndexByKey[windowRow["first_message_key"]]
	lastIndex, lastFound := messageIndexByKey[windowRow["last_message_key"]]
	if !firstFound || !lastFound || lastIndex < firstIndex {
		return nil
	}
	return messageRowList[firstIndex : lastIndex+1]
}

// contextTextOfWindow renders the messages of 1 window around 1 carrier message.
//
// The 5 messages before the carrier and the 5 after it come first, because the
// entry needs the exchange that produced it. The first 10 and the last 10 of the
// window follow, so a reader sees where in the window the exchange sits.
func contextTextOfWindow(windowMessageRowList []map[string]string,
	carrierMessageKey string) string {
	if len(windowMessageRowList) == 0 {
		return "   (the window has no message in data/messages.csv)"
	}
	textBuilder := &strings.Builder{}
	carrierIndex := -1
	for messageIndex, messageRow := range windowMessageRowList {
		if messageRow["message_key"] == carrierMessageKey {
			carrierIndex = messageIndex
			break
		}
	}
	if carrierIndex >= 0 && len(windowMessageRowList) > ContextHeadCount+ContextTailCount {
		firstIndex := carrierIndex - ContextAroundCount
		if firstIndex < 0 {
			firstIndex = 0
		}
		lastIndex := carrierIndex + ContextAroundCount
		if lastIndex > len(windowMessageRowList)-1 {
			lastIndex = len(windowMessageRowList) - 1
		}
		if firstIndex > 0 {
			fmt.Fprintf(textBuilder, "   ... %d messages before ...\n", firstIndex)
		}
		for _, messageRow := range windowMessageRowList[firstIndex : lastIndex+1] {
			textBuilder.WriteString(contextLineTextOf(messageRow))
		}
		if lastIndex < len(windowMessageRowList)-1 {
			fmt.Fprintf(textBuilder, "   ... %d messages after ...\n",
				len(windowMessageRowList)-1-lastIndex)
		}
		return textBuilder.String()
	}
	headCount := len(windowMessageRowList)
	if headCount > ContextHeadCount {
		headCount = ContextHeadCount
	}
	for _, messageRow := range windowMessageRowList[:headCount] {
		textBuilder.WriteString(contextLineTextOf(messageRow))
	}
	if len(windowMessageRowList) > ContextHeadCount+ContextTailCount {
		fmt.Fprintf(textBuilder, "   ... %d messages between ...\n",
			len(windowMessageRowList)-ContextHeadCount-ContextTailCount)
		for _, messageRow := range windowMessageRowList[len(windowMessageRowList)-ContextTailCount:] {
			textBuilder.WriteString(contextLineTextOf(messageRow))
		}
	}
	return textBuilder.String()
}

// contextLineTextOf renders 1 message as `<message_key> <from>: <text>`.
func contextLineTextOf(messageRow map[string]string) string {
	messageText := strings.Join(strings.Fields(messageRow["text"]), " ")
	if len(messageText) > 400 {
		messageText = messageText[:400] + " ..."
	}
	return fmt.Sprintf("   %s %s: %s\n", messageRow["message_key"], messageRow["from"],
		messageText)
}

// carrierTextOf returns the text of the message the entry names.
func carrierTextOf(messageKey string, windowMessageRowList []map[string]string) string {
	for _, messageRow := range windowMessageRowList {
		if messageRow["message_key"] != messageKey {
			continue
		}
		return fmt.Sprintf("%s: %s", messageRow["from"],
			quoteTextOf(messageRow["text"], QuoteCharCap))
	}
	return ""
}

// entryMessageIdPattern matches the message id a model answer appends to an
// entry, as in `cross correlation -> slow down | 593115`.
var entryMessageIdPattern = regexp.MustCompile(`\|\s*([0-9]{4,8})\s*$`)

// messageRowOfMessageId returns the message of the window with that Telegram id.
func messageRowOfMessageId(messageId string,
	windowMessageRowList []map[string]string) (map[string]string, bool) {
	for _, messageRow := range windowMessageRowList {
		if messageRow["message_id"] == messageId {
			return messageRow, true
		}
	}
	return nil, false
}

// causalSplitOf splits `<cause> -> <effect>` into its 2 halves.
func causalSplitOf(entryText string) (string, string) {
	arrowIndex := strings.Index(entryText, "->")
	if arrowIndex < 0 {
		return "", ""
	}
	causeText := strings.TrimSpace(entryText[:arrowIndex])
	effectText := strings.TrimSpace(entryText[arrowIndex+2:])
	effectText = strings.TrimSpace(entryMessageIdPattern.ReplaceAllString(effectText, ""))
	return causeText, effectText
}

// artifactTextOf returns the artifact the entry changes.
func artifactTextOf(entryText string, matchedPhrase string) string {
	lowerEntryText := strings.ToLower(entryText)
	phraseIndex := strings.Index(lowerEntryText, matchedPhrase)
	if phraseIndex < 0 {
		return ""
	}
	afterText := strings.TrimSpace(entryText[phraseIndex+len(matchedPhrase):])
	afterText = strings.TrimLeft(afterText, ":, ")
	beforeText := strings.TrimSpace(entryText[:phraseIndex])
	if len(afterText) >= 3 {
		return cutArtifactText(afterText)
	}
	return cutArtifactText(beforeText)
}

// cutArtifactText cuts an artifact at its first separator or at 90 characters.
func cutArtifactText(artifactText string) string {
	for _, separator := range []string{" | ", ", ", "; ", ". "} {
		if separatorIndex := strings.Index(artifactText, separator); separatorIndex > 0 {
			artifactText = artifactText[:separatorIndex]
		}
	}
	if len(artifactText) > 90 {
		artifactText = artifactText[:90] + " ..."
	}
	return strings.TrimSpace(artifactText)
}

// paperArxivIdPattern matches an arXiv id inside a text.
var paperArxivIdPattern = regexp.MustCompile(`\b[0-9]{4}\.[0-9]{4,5}\b`)

// buildPaperFieldRecordList returns the entries of the `papers` field that the
// chat asks a reader to read, try, or reproduce.
//
// The title is the part of the entry before ` | `, the identifier comes from
// data/papers.csv, and `asked by` is the chat sentence of the carrier message.
func buildPaperFieldRecordList(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int,
	paperFieldCount int) []ReportEntryRecord {
	entryRecordList := make([]ReportEntryRecord, 0, 128)
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if summaryItemRow["field"] != "papers" {
			continue
		}
		rawText := strings.TrimSpace(summaryItemRow["item"])
		if rawText == "" {
			continue
		}
		titleText, noteText := splitTitleAndNoteOf(rawText)
		if matchedPaperAskPhraseOf(rawText) == "" {
			continue
		}
		windowId := summaryItemRow["window_id"]
		windowRow := windowRowByWindowId[windowId]
		windowMessageRowList := messageRowListOfWindow(inputTables.MessageRowList,
			messageIndexByKey, windowRow)
		carrierMessageRow, carrierNote := carrierMessageRowOfEntry(rawText,
			windowMessageRowList)
		identifierText, tableTitleText := paperIdentifierOf(rawText, titleText,
			inputTables.PaperRowList)
		if paperTitleIsEmptyOf(titleText) {
			titleText = tableTitleText
		}
		if paperTitleIsEmptyOf(titleText) {
			titleText = "(the table holds no title)"
		}
		entryRecordList = append(entryRecordList, ReportEntryRecord{
			EntryText:      titleText,
			NoteText:       noteText,
			WindowId:       windowId,
			Month:          summaryItemRow["month"],
			FieldName:      "papers",
			CarrierKey:     carrierMessageRow["message_key"],
			CarrierNote:    carrierNote,
			CarrierFrom:    carrierMessageRow["from"],
			CarrierText:    quoteTextOf(carrierMessageRow["text"], QuoteCharCap),
			IdentifierText: identifierText,
			AskedByText: askedByTextOf(windowMessageRowList, carrierMessageRow,
				titleText, rawText, noteText),
			MatchedPhrase: matchedPaperAskPhraseOf(rawText),
			ContextText: contextTextOfWindow(windowMessageRowList,
				carrierMessageRow["message_key"]),
		})
	}
	sort.SliceStable(entryRecordList, func(leftIndex, rightIndex int) bool {
		if entryRecordList[leftIndex].CarrierKey != entryRecordList[rightIndex].CarrierKey {
			return entryRecordList[leftIndex].CarrierKey < entryRecordList[rightIndex].CarrierKey
		}
		return entryRecordList[leftIndex].EntryText < entryRecordList[rightIndex].EntryText
	})
	return dedupePaperEntryRecordList(entryRecordList)
}

// paperTitleIsEmptyOf reports whether a title text holds no letter, which means
// the summary states an identifier and no title.
func paperTitleIsEmptyOf(titleText string) bool {
	for _, runeValue := range strings.ToLower(titleText) {
		if runeValue >= 'a' && runeValue <= 'z' {
			return false
		}
	}
	return true
}

// dedupePaperEntryRecordList keeps 1 block per paper and states how many other
// windows name it.
//
// A paper a reader should try is 1 paper, even when the chat names it in
// several windows, so a repeated block would read as a second paper.
func dedupePaperEntryRecordList(entryRecordList []ReportEntryRecord) []ReportEntryRecord {
	keptRecordList := make([]ReportEntryRecord, 0, len(entryRecordList))
	indexByPaperKey := make(map[string]int, len(entryRecordList))
	for _, entryRecord := range entryRecordList {
		paperKey := entryRecord.IdentifierText
		if strings.HasPrefix(paperKey, "(") {
			paperKey = normalizeTitleTextOf(entryRecord.EntryText)
		}
		keptIndex, keptFound := indexByPaperKey[paperKey]
		if !keptFound {
			indexByPaperKey[paperKey] = len(keptRecordList)
			keptRecordList = append(keptRecordList, entryRecord)
			continue
		}
		keptRecordList[keptIndex].AlsoNamedCount++
	}
	return keptRecordList
}

// askedByTextOf returns the chat sentence that asks a reader to read, try, or
// reproduce 1 paper.
//
// A sentence qualifies when it holds an ask phrase and shares a content word
// with the paper title or the entry text. When the chat holds no such sentence,
// the function returns the message that holds the identifier, and the note the
// summary states, so the reader still sees where the paper came from.
func askedByTextOf(windowMessageRowList []map[string]string,
	carrierMessageRow map[string]string, titleText string, entryText string,
	noteText string) string {
	entryWordSet := contentWordSetOf(titleText + " " + entryText)
	bestSentenceText := ""
	bestWordMatchCount := 0
	for _, messageRow := range windowMessageRowList {
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			if matchedPaperAskPhraseOf(sentenceText) == "" {
				continue
			}
			wordMatchCount := sharedWordCountOf(entryWordSet, contentWordSetOf(sentenceText))
			if wordMatchCount > bestWordMatchCount {
				bestSentenceText = strings.Join(strings.Fields(sentenceText), " ")
				bestWordMatchCount = wordMatchCount
			}
		}
	}
	if bestWordMatchCount >= 1 {
		return cutAskedByText(bestSentenceText)
	}
	carrierText := strings.Join(strings.Fields(carrierMessageRow["text"]), " ")
	if noteText != "" {
		return fmt.Sprintf("%s (the chat states no ask sentence; the summary note says: %s)",
			cutAskedByText(carrierText), noteText)
	}
	return cutAskedByText(carrierText)
}

// splitSentenceListOf splits 1 message into its sentences.
func splitSentenceListOf(messageText string) []string {
	sentenceList := make([]string, 0, 8)
	textBuilder := &strings.Builder{}
	for _, runeValue := range messageText {
		if runeValue == '.' || runeValue == '!' || runeValue == '?' || runeValue == '\n' {
			sentenceText := strings.TrimSpace(textBuilder.String())
			if len(sentenceText) >= 8 {
				sentenceList = append(sentenceList, sentenceText)
			}
			textBuilder.Reset()
			continue
		}
		textBuilder.WriteRune(runeValue)
	}
	if sentenceText := strings.TrimSpace(textBuilder.String()); len(sentenceText) >= 8 {
		sentenceList = append(sentenceList, sentenceText)
	}
	return sentenceList
}

// cutAskedByText cuts an ask sentence to 500 characters.
func cutAskedByText(askedByText string) string {
	if len(askedByText) > 500 {
		return askedByText[:500] + " ..."
	}
	return askedByText
}

// splitTitleAndNoteOf splits `<title> | <note>` at the first ` | `.
func splitTitleAndNoteOf(entryText string) (string, string) {
	separatorIndex := strings.Index(entryText, " | ")
	if separatorIndex < 0 {
		return entryText, ""
	}
	return strings.TrimSpace(entryText[:separatorIndex]),
		strings.TrimSpace(entryText[separatorIndex+3:])
}

// paperIdentifierOf returns the identifier of 1 paper and the title the paper
// table holds.
//
// The identifier is the arXiv id or the DOI the paper table holds for the entry,
// matched on the arXiv id of the entry text or on the first 40 characters of its
// title.
func paperIdentifierOf(entryText string, titleText string,
	paperRowList []map[string]string) (string, string) {
	entryArxivId := ""
	if idMatch := paperArxivIdPattern.FindString(entryText); idMatch != "" {
		entryArxivId = idMatch
	}
	normalizedTitle := normalizeTitleTextOf(titleText)
	for _, paperRow := range paperRowList {
		rowArxivId := strings.TrimSpace(paperRow["arxiv_id"])
		if entryArxivId != "" && rowArxivId == entryArxivId {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
		if entryArxivId != "" && strings.Contains(paperRow["doi"], entryArxivId) {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
		if len(normalizedTitle) >= 12 &&
			normalizeTitleTextOf(paperRow["title"]) == normalizedTitle {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
	}
	if entryArxivId != "" {
		return "arXiv:" + entryArxivId, ""
	}
	return "(the table holds no arXiv id and no DOI)", ""
}

// paperIdentifierTextOf states the identifier of 1 paper table row.
func paperIdentifierTextOf(paperRow map[string]string) string {
	if strings.TrimSpace(paperRow["arxiv_id"]) != "" {
		return "arXiv:" + paperRow["arxiv_id"]
	}
	if strings.TrimSpace(paperRow["doi"]) != "" {
		return "doi:" + paperRow["doi"]
	}
	return "(the table holds no arXiv id and no DOI)"
}

// normalizeTitleTextOf lowercases a title and keeps its letters and digits.
func normalizeTitleTextOf(titleText string) string {
	textBuilder := &strings.Builder{}
	for _, runeValue := range strings.ToLower(titleText) {
		if (runeValue >= 'a' && runeValue <= 'z') || (runeValue >= '0' && runeValue <= '9') {
			textBuilder.WriteRune(runeValue)
		}
	}
	return textBuilder.String()
}

// countCarrierNoteOfEntryRecordList counts the entries by the note that states
// how their carrier message was found.
func countCarrierNoteOfEntryRecordList(entryRecordListList ...[]ReportEntryRecord) string {
	noteCount := make(map[string]int, 8)
	for _, entryRecordList := range entryRecordListList {
		for _, entryRecord := range entryRecordList {
			noteCount[carrierNoteKeyOf(entryRecord.CarrierNote)]++
		}
	}
	noteKeyList := make([]string, 0, len(noteCount))
	for noteKey := range noteCount {
		noteKeyList = append(noteKeyList, noteKey)
	}
	sort.Strings(noteKeyList)
	partList := make([]string, 0, len(noteKeyList))
	for _, noteKey := range noteKeyList {
		partList = append(partList, fmt.Sprintf("%s %d", noteKey, noteCount[noteKey]))
	}
	return strings.Join(partList, ", ")
}

// carrierNoteKeyOf reduces a carrier note to its kind, so `words 4` and
// `words 7` count together.
func carrierNoteKeyOf(carrierNote string) string {
	if strings.HasPrefix(carrierNote, "words") {
		return "words"
	}
	return carrierNote
}

// writeReportFile writes 1 report with its count table.
//
// The count table states the count the report holds beside the count
// data/summary_items.csv holds for the same field, in 1 of 2 forms: `equal`
// when the section holds the whole field, and `part` when the section holds a
// part of it and the complement sits in another section. The stage returns an
// error when either form does not hold.
func writeReportFile(projectFolderPath string, reportFileName string, reportSubject string,
	sectionRecordList []ReportSectionRecord) error {
	textBuilder := &strings.Builder{}
	fmt.Fprintf(textBuilder, "%s -- %s\n", reportFileName, reportSubject)
	fmt.Fprintf(textBuilder, "source: data/summary_items.csv, data/windows.csv, data/messages.csv, data/papers.csv\n")
	fmt.Fprintf(textBuilder, "written by: transcriptextraction directions\n")
	fmt.Fprintf(textBuilder, "\nA block holds the entry, the message that carries it, and the messages of\n")
	fmt.Fprintf(textBuilder, "its window around that message. Every text is copied from a table.\n")
	fmt.Fprintf(textBuilder, "The carrier note states how the carrier was found: `id` is the message id\n")
	fmt.Fprintf(textBuilder, "the entry appends, `exact` is a message the entry quotes, `words N` is the\n")
	fmt.Fprintf(textBuilder, "message that shares N content words, `weak 1` is 1 word, and `window` is\n")
	fmt.Fprintf(textBuilder, "the first message of the window when no message shares a word.\n")

	fmt.Fprintf(textBuilder, "\n== COUNTS ==\n")
	fmt.Fprintf(textBuilder, "   %-46s %8s %8s  %s\n", "section", "in file", "in source", "form")
	for _, sectionRecord := range sectionRecordList {
		entryCount := len(sectionRecord.EntryRecordList)
		formText := ""
		if CountFormOf(sectionRecord) == "equal" {
			if entryCount != sectionRecord.SourceCount {
				return fmt.Errorf("%s: section %s holds %d entries and %s holds %d",
					reportFileName, sectionRecord.SectionTitle, entryCount,
					sectionRecord.FieldName, sectionRecord.SourceCount)
			}
			formText = fmt.Sprintf("equal (%s)", sectionRecord.FieldName)
		} else {
			if entryCount+sectionRecord.PartitionComplementCount != sectionRecord.SourceCount {
				return fmt.Errorf("%s: section %s holds %d entries and %d in another section, and %s holds %d",
					reportFileName, sectionRecord.SectionTitle, entryCount,
					sectionRecord.PartitionComplementCount, sectionRecord.FieldName,
					sectionRecord.SourceCount)
			}
			formText = fmt.Sprintf("part (%s): %d + %d = %d", sectionRecord.FieldName,
				entryCount, sectionRecord.PartitionComplementCount,
				sectionRecord.SourceCount)
		}
		fmt.Fprintf(textBuilder, "   %-46s %8d %8d  %s\n", sectionRecord.SectionTitle,
			entryCount, sectionRecord.SourceCount, formText)
	}

	for _, sectionRecord := range sectionRecordList {
		fmt.Fprintf(textBuilder, "\n== %s (%d of %d) ==\n", sectionRecord.SectionTitle,
			len(sectionRecord.EntryRecordList), sectionRecord.SourceCount)
		for entryIndex, entryRecord := range sectionRecord.EntryRecordList {
			writeEntryBlock(textBuilder, sectionRecord.SectionTitle, entryIndex, entryRecord)
		}
	}

	outputPath := filepath.Join(projectFolderPath, ReportFolderName, reportFileName)
	if writeError := os.WriteFile(outputPath, []byte(textBuilder.String()), 0o644); writeError != nil {
		return fmt.Errorf("cannot write %s: %w", outputPath, writeError)
	}
	return nil
}

// writeEntryBlock writes 1 entry of 1 report.
func writeEntryBlock(textBuilder *strings.Builder, sectionTitle string, entryIndex int,
	entryRecord ReportEntryRecord) {
	fmt.Fprintf(textBuilder, "\n-- %s entry %06d --\n", sectionTitle, entryIndex+1)
	if entryRecord.CarrierKey != "" {
		fmt.Fprintf(textBuilder, "message_key: %s (%s)\n", entryRecord.CarrierKey,
			entryRecord.CarrierNote)
	}
	fmt.Fprintf(textBuilder, "window_id:   %s (%s)\n", entryRecord.WindowId, entryRecord.Month)
	if entryRecord.MatchedPhrase != "" {
		fmt.Fprintf(textBuilder, "matched:     %s\n", entryRecord.MatchedPhrase)
	}
	if entryRecord.ArtifactText != "" {
		fmt.Fprintf(textBuilder, "artifact:    %s\n", entryRecord.ArtifactText)
	}
	if entryRecord.IdentifierText != "" {
		fmt.Fprintf(textBuilder, "identifier:  %s\n", entryRecord.IdentifierText)
	}
	if entryRecord.AlsoNamedCount > 0 {
		fmt.Fprintf(textBuilder, "also named:  %d other window(s) name this paper\n",
			entryRecord.AlsoNamedCount)
	}
	if entryRecord.AskedByText != "" {
		fmt.Fprintf(textBuilder, "asked by:    %s\n", entryRecord.AskedByText)
	}
	if entryRecord.NoteText != "" {
		fmt.Fprintf(textBuilder, "note:        %s\n", entryRecord.NoteText)
	}
	fmt.Fprintf(textBuilder, "entry:       %s\n", entryRecord.EntryText)
	if entryRecord.CauseText != "" {
		fmt.Fprintf(textBuilder, "cause:       %s\n", entryRecord.CauseText)
		fmt.Fprintf(textBuilder, "effect:      %s\n", entryRecord.EffectText)
	}
	if entryRecord.CarrierKey != "" {
		fmt.Fprintf(textBuilder, "carrier:     %s: %s\n", entryRecord.CarrierFrom,
			entryRecord.CarrierText)
	}
	fmt.Fprintf(textBuilder, "context:\n%s", entryRecord.ContextText)
}

// CheckReports checks the 6 reports: every message key exists in
// data/messages.csv, and every count table line matches
// data/summary_items.csv.
func CheckReports(projectFolderPath string) error {
	if countError := checkCountTable(projectFolderPath); countError != nil {
		return countError
	}
	return checkMessageKey(projectFolderPath)
}

// reportFileNameListOf returns the 6 report files.
func reportFileNameListOf() []string {
	return []string{ReportTopicFileName, ReportTaskFileName, ReportVariantFileName,
		ReportPaperFileName, ReportCausalFileName, ResearchItemFileName}
}

// checkMessageKey checks that every message key a report prints exists in
// data/messages.csv.
func checkMessageKey(projectFolderPath string) error {
	messageTable, messageError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "messages.csv"))
	if messageError != nil {
		return messageError
	}
	knownKeySet := make(map[string]bool, len(messageTable.RowList))
	for _, messageRow := range messageTable.RowList {
		knownKeySet[messageRow["message_key"]] = true
	}
	reportFileNameList := reportFileNameListOf()
	checkedKeyCount := 0
	unknownKeyCount := 0
	exampleList := make([]string, 0, 5)
	for _, reportFileName := range reportFileNameList {
		reportText, readError := os.ReadFile(
			filepath.Join(projectFolderPath, ReportFolderName, reportFileName))
		if readError != nil {
			return fmt.Errorf("cannot read %s: %w", reportFileName, readError)
		}
		for _, keyMatch := range reportMessageKeyPattern.FindAllStringSubmatch(
			string(reportText), -1) {
			messageKey := keyMatch[1]
			checkedKeyCount++
			if knownKeySet[messageKey] {
				continue
			}
			unknownKeyCount++
			if len(exampleList) < 5 {
				exampleList = append(exampleList, reportFileName+" "+messageKey)
			}
		}
	}
	if unknownKeyCount > 0 {
		return fmt.Errorf("%d unknown message keys over %d reports: %s", unknownKeyCount,
			len(reportFileNameList), strings.Join(exampleList, ", "))
	}
	fmt.Printf("%d unknown message keys over %d reports (%d keys checked)\n",
		unknownKeyCount, len(reportFileNameList), checkedKeyCount)
	return nil
}

// reportMessageKeyPattern matches a message key where a report prints one.
var reportMessageKeyPattern = regexp.MustCompile(`(?m)^(?:message_key: |   |carrier: *)([0-9]{6,7}-[0-9]{6})\b`)

// countTableLinePattern matches 1 line of a count table.
var countTableLinePattern = regexp.MustCompile(
	`^\s{3}(\S.*?)\s{2,}([0-9]+)\s+([0-9]+)\s+(equal|part) \(([a-z]+)\)(.*)$`)

// partitionLinePattern matches the 3 numbers of a `part` count line.
var partitionLinePattern = regexp.MustCompile(`([0-9]+) \+ ([0-9]+) = ([0-9]+)`)

// checkCountTable re-reads every count table line of the 5 reports and compares
// it with data/summary_items.csv.
func checkCountTable(projectFolderPath string) error {
	summaryItemTable, summaryItemError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "summary_items.csv"))
	if summaryItemError != nil {
		return summaryItemError
	}
	fieldCount := countFieldOfSummaryItemRowList(summaryItemTable.RowList)
	checkedLineCount := 0
	mismatchCount := 0
	exampleList := make([]string, 0, 5)
	for _, reportFileName := range reportFileNameListOf() {
		if reportFileName == ResearchItemFileName {
			// The itemized report counts blocks and grounding, not fields.
			continue
		}
		reportText, readError := os.ReadFile(
			filepath.Join(projectFolderPath, ReportFolderName, reportFileName))
		if readError != nil {
			return fmt.Errorf("cannot read %s: %w", reportFileName, readError)
		}
		for _, reportLine := range strings.Split(string(reportText), "\n") {
			lineMatch := countTableLinePattern.FindStringSubmatch(reportLine)
			if lineMatch == nil {
				continue
			}
			checkedLineCount++
			sectionTitle := strings.TrimSpace(lineMatch[1])
			entryCount, _ := strconv.Atoi(lineMatch[2])
			sourceCount, _ := strconv.Atoi(lineMatch[3])
			countForm := lineMatch[4]
			fieldName := lineMatch[5]
			tailText := lineMatch[6]
			lineErrorText := ""
			if fieldCount[fieldName] != sourceCount {
				lineErrorText = fmt.Sprintf("%s: %s states %d for field %s and the table holds %d",
					reportFileName, sectionTitle, sourceCount, fieldName,
					fieldCount[fieldName])
			} else if countForm == "equal" && entryCount != sourceCount {
				lineErrorText = fmt.Sprintf("%s: %s holds %d entries and the field holds %d",
					reportFileName, sectionTitle, entryCount, sourceCount)
			} else if countForm == "part" {
				partitionMatch := partitionLinePattern.FindStringSubmatch(tailText)
				if partitionMatch == nil {
					lineErrorText = fmt.Sprintf("%s: %s states no partition",
						reportFileName, sectionTitle)
				} else {
					firstCount, _ := strconv.Atoi(partitionMatch[1])
					secondCount, _ := strconv.Atoi(partitionMatch[2])
					sumCount, _ := strconv.Atoi(partitionMatch[3])
					if firstCount != entryCount || firstCount+secondCount != sumCount ||
						sumCount != sourceCount {
						lineErrorText = fmt.Sprintf("%s: %s states %d + %d = %d with %d in the file",
							reportFileName, sectionTitle, firstCount, secondCount, sumCount,
							entryCount)
					}
				}
			}
			if lineErrorText == "" {
				continue
			}
			mismatchCount++
			if len(exampleList) < 5 {
				exampleList = append(exampleList, lineErrorText)
			}
		}
	}
	if mismatchCount > 0 {
		return fmt.Errorf("%d count mismatches over %d count lines: %s", mismatchCount,
			checkedLineCount, strings.Join(exampleList, "; "))
	}
	fmt.Printf("%d count mismatches over %d count lines\n", mismatchCount, checkedLineCount)
	return nil
}
