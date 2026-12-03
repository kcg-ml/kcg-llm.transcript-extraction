package directions

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
)

// ReportFolderName is the folder under the project root that holds the 5
// reports.
//
// A report is a file a reader opens, so it sits in its own folder beside
// todo.txt and not under data/.
const ReportFolderName = "reports"

// The 5 report file names, 1 per question a reader asks of the chat.
const (
	ReportTopicFileName   = "research-topics.txt"
	ReportTaskFileName    = "research-tasks.txt"
	ReportVariantFileName = "llm-variants.txt"
	ReportPaperFileName   = "papers-to-try.txt"
	ReportCausalFileName  = "causal-reasons.txt"
)

// ContextHeadCount, ContextTailCount, and ContextAroundCount bound the context
// of 1 entry.
//
// A window of 10 messages prints whole. A window of 100 messages would bury the
// entry, so the context holds the 5 messages before the carrier message and the
// 5 after it, then the first 10 and the last 10 of the window.
const (
	ContextHeadCount   = 10
	ContextTailCount   = 10
	ContextAroundCount = 5
)

// variantPhraseList holds the phrases that mark a change to an artifact that
// already exists.
//
// An entry that matches 1 of them is a variant, so it is listed with the
// phrase it matched. A reader then sees why the entry is called a variant.
var variantPhraseList = []string{
	"instead of", "you need to try", "you should try", "what if we",
	"modify", "change", "replace", "swap", "switch to", "remove", "drop",
	"try",
}

// paperAskPhraseList holds the phrases that ask a reader to read, try, or
// reproduce a paper.
var paperAskPhraseList = []string{
	"read", "try", "reproduce", "replicate", "check out", "look at",
	"worth reading", "paper to", "implement",
}

// ReportInputTables holds the 4 tables the stage reads.
type ReportInputTables struct {
	SummaryItemRowList []map[string]string
	WindowRowList      []map[string]string
	MessageRowList     []map[string]string
	PaperRowList       []map[string]string
}

// ReportEntryRecord is 1 entry of 1 report.
//
// EntryText is copied from the source table. MessageKey is the key of the
// message whose text carries the entry, and MessageKeyNote states how the key
// was found, so a reader knows whether the key is exact.
type ReportEntryRecord struct {
	EntryText       string
	WindowId        string
	MessageKey      string
	MessageKeyNote  string
	MatchedPhrase   string
	ArtifactText    string
	IdentifierText  string
	AskSentenceText string
	CarrierText     string
	CauseText       string
	EffectText      string
	ContextText     string
	Month           string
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
	for _, paperRow := range inputTables.PaperRowList {
		if _, windowFound := windowRowByWindowId[paperRow["window_id"]]; !windowFound {
			return fmt.Errorf("data/papers.csv window_id %s of paper %s has no row in data/windows.csv",
				paperRow["window_id"], paperRow["paper_key"])
		}
	}

	reportFolderPath := filepath.Join(projectFolderPath, ReportFolderName)
	if mkdirError := os.MkdirAll(reportFolderPath, 0o755); mkdirError != nil {
		return fmt.Errorf("cannot create %s: %w", reportFolderPath, mkdirError)
	}

	summaryFieldCount := countFieldOfSummaryItemRowList(inputTables.SummaryItemRowList)

	// 1. TOPICS and the open directions.
	topicRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "topics")
	openRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "open")

	// 2. EXPERIMENTS and the SUGGESTIONS that name no change.
	experimentRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "experiments")
	suggestionRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "suggestions")
	variantRecordList := make([]ReportEntryRecord, 0, 64)
	plainSuggestionRecordList := make([]ReportEntryRecord, 0, len(suggestionRecordList))
	for _, suggestionRecord := range suggestionRecordList {
		if matchedPhrase := matchedVariantPhraseOf(suggestionRecord.EntryText); matchedPhrase != "" {
			suggestionRecord.MatchedPhrase = matchedPhrase
			suggestionRecord.ArtifactText = artifactTextOf(suggestionRecord.EntryText, matchedPhrase)
			variantRecordList = append(variantRecordList, suggestionRecord)
			continue
		}
		plainSuggestionRecordList = append(plainSuggestionRecordList, suggestionRecord)
	}

	if len(plainSuggestionRecordList)+len(variantRecordList) != summaryFieldCount["suggestions"] {
		return fmt.Errorf("suggestions split: %d tasks + %d variants != %d suggestions",
			len(plainSuggestionRecordList), len(variantRecordList),
			summaryFieldCount["suggestions"])
	}

	// 3. CAUSAL and REASONS.
	causalRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "causal")
	reasonRecordList := entryRecordListOfField(inputTables, windowRowByWindowId,
		messageIndexByKey, "reasons")

	// 4. The papers the chat asks a reader to read, try, or reproduce.
	paperRecordList := buildPaperRecordList(inputTables, windowRowByWindowId,
		messageIndexByKey)

	writeError := writeReportFile(projectFolderPath, ReportTopicFileName,
		"research topics and the directions the chat leaves open",
		[]ReportSectionRecord{
			{SectionTitle: "TOPICS", FieldName: "topics", EntryRecordList: topicRecordList,
				FieldCount: summaryFieldCount["topics"]},
			{SectionTitle: "DIRECTIONS (the questions the chat leaves open)", FieldName: "open",
				EntryRecordList: openRecordList, FieldCount: summaryFieldCount["open"]},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportTaskFileName,
		"planned experiments and proposed tasks",
		[]ReportSectionRecord{
			{SectionTitle: "EXPERIMENTS", FieldName: "experiments",
				EntryRecordList: experimentRecordList, FieldCount: summaryFieldCount["experiments"]},
			{SectionTitle: "TASKS (suggestions that name no change)", FieldName: "suggestions",
				EntryRecordList: plainSuggestionRecordList,
				FieldCount:      summaryFieldCount["suggestions"] - len(variantRecordList)},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportVariantFileName,
		"variants: every suggestion that names a change to an existing artifact",
		[]ReportSectionRecord{
			{SectionTitle: "VARIANTS", FieldName: "suggestions",
				EntryRecordList: variantRecordList, FieldCount: summaryFieldCount["suggestions"],
				SubsetOfSource: true},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportPaperFileName,
		"papers the chat asks a reader to read, try, or reproduce",
		[]ReportSectionRecord{
			{SectionTitle: "PAPERS TO TRY", FieldName: "papers.csv",
				EntryRecordList: paperRecordList, FieldCount: len(inputTables.PaperRowList),
				SubsetOfSource: true},
		})
	if writeError != nil {
		return writeError
	}
	writeError = writeReportFile(projectFolderPath, ReportCausalFileName,
		"causal pairs and the reasons a speaker gives",
		[]ReportSectionRecord{
			{SectionTitle: "CAUSAL", FieldName: "causal", EntryRecordList: causalRecordList,
				FieldCount: summaryFieldCount["causal"]},
			{SectionTitle: "REASONS", FieldName: "reasons", EntryRecordList: reasonRecordList,
				FieldCount: summaryFieldCount["reasons"]},
		})
	if writeError != nil {
		return writeError
	}

	fmt.Printf("wrote 5 reports  %s/  topics %d, tasks %d, variants %d, papers %d, causal %d\n",
		ReportFolderName, len(topicRecordList), len(experimentRecordList)+len(plainSuggestionRecordList),
		len(variantRecordList), len(paperRecordList), len(causalRecordList))
	return nil
}

// ReportSectionRecord is 1 section of 1 report, with the 2 counts it states.
type ReportSectionRecord struct {
	SectionTitle    string
	FieldName       string
	EntryRecordList []ReportEntryRecord
	FieldCount      int
	// SubsetOfSource states that the section holds a part of the field, not
	// all of it, so its count is at most the source count.
	SubsetOfSource bool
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
		windowRow, windowFound := windowRowByWindowId[windowId]
		if !windowFound {
			// A row with no window cannot show its context, so the stage
			// stops instead of writing an entry a reader cannot check.
			continue
		}
		windowMessageRowList := messageRowListOfWindow(inputTables.MessageRowList,
			messageIndexByKey, windowRow)
		// A model answer often ends an entry with `| <message id>`, which names
		// the message exactly, so that id is tried first.
		messageKey, messageKeyNote := "", ""
		if idMatch := entryMessageIdPattern.FindStringSubmatch(entryText); idMatch != nil {
			if messageRow, messageFound := messageRowOfMessageId(idMatch[1], windowMessageRowList); messageFound {
				messageKey, messageKeyNote = messageRow["message_key"], "id"
			}
		}
		if messageKeyNote == "" {
			messageKey, messageKeyNote = messageKeyOfEntryText(entryText, windowMessageRowList,
				windowRow)
		}
		causeText, effectText := "", ""
		if fieldName == "causal" {
			causeText, effectText = causalSplitOf(entryText)
		}
		entryRecordList = append(entryRecordList, ReportEntryRecord{
			EntryText:      entryText,
			WindowId:       windowId,
			MessageKey:     messageKey,
			MessageKeyNote: messageKeyNote,
			CarrierText:    carrierTextOf(messageKey, windowMessageRowList),
			CauseText:      causeText,
			EffectText:     effectText,
			ContextText:    contextTextOfWindow(windowMessageRowList, messageKey),
			Month:          summaryItemRow["month"],
		})
	}
	sort.SliceStable(entryRecordList, func(leftIndex, rightIndex int) bool {
		return entryRecordList[leftIndex].MessageKey < entryRecordList[rightIndex].MessageKey
	})
	return entryRecordList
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

// messageKeyOfEntryText returns the key of the message whose text carries the
// entry.
//
// The match is on the first 40 characters of the entry, in lower case. A
// summary is written by a model, so it often rephrases the message; when no
// message carries the entry text, the window's first key is returned and the
// note says so, so the reader knows the key is the window and not the sentence.
func messageKeyOfEntryText(entryText string, windowMessageRowList []map[string]string,
	windowRow map[string]string) (string, string) {
	lowerEntryText := strings.ToLower(entryText)
	// A summary is often longer than the message it summarizes, so a message
	// that the entry starts with is the message the entry came from.
	for _, messageRow := range windowMessageRowList {
		lowerMessageText := strings.ToLower(strings.TrimSpace(messageRow["text"]))
		if len(lowerMessageText) >= 12 && strings.HasPrefix(lowerEntryText, lowerMessageText) {
			return messageRow["message_key"], "exact"
		}
	}
	probeText := lowerEntryText
	if len(probeText) > 40 {
		probeText = probeText[:40]
	}
	for _, messageRow := range windowMessageRowList {
		if strings.Contains(strings.ToLower(messageRow["text"]), probeText) {
			return messageRow["message_key"], "exact"
		}
	}
	// A shorter probe catches an entry the model cut short.
	shortProbeText := probeText
	if len(shortProbeText) > 20 {
		shortProbeText = shortProbeText[:20]
	}
	for _, messageRow := range windowMessageRowList {
		if strings.Contains(strings.ToLower(messageRow["text"]), shortProbeText) {
			return messageRow["message_key"], "partial"
		}
	}
	return windowRow["first_message_key"], "window"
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
	return fmt.Sprintf("   %s %s: %s\n", messageRow["message_key"], messageRow["from"], messageText)
}

// PhrasePatternRecord is 1 phrase with the word-boundary pattern that finds it.
//
// The pattern is a word-boundary pattern, so `read` does not match `ready` and
// `try` does not match `geometry`.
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

// variantPhrasePatternRecordList holds the compiled variant phrases.
var variantPhrasePatternRecordList = buildPhrasePatternRecordList(variantPhraseList)

// paperAskPhrasePatternRecordList holds the compiled paper-ask phrases.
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

// entryMessageIdPattern matches the message id a model answer appends to an
// entry, as in `cross correlation -> slow down | 593115`.
var entryMessageIdPattern = regexp.MustCompile(`\|\s*([0-9]{4,8})\s*$`)

// messageRowOfMessageId returns the message of the window with that Telegram id.
func messageRowOfMessageId(messageId string, windowMessageRowList []map[string]string) (map[string]string, bool) {
	for _, messageRow := range windowMessageRowList {
		if messageRow["message_id"] == messageId {
			return messageRow, true
		}
	}
	return nil, false
}

// causalSplitOf splits `<cause> -> <effect>` into its 2 halves.
//
// The effect drops the message id a model answer appends, because that id is
// the key of the entry and not part of the effect.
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

// carrierTextOf returns the text of the message the entry names, so a reader
// reads the sentence and its source side by side.
func carrierTextOf(messageKey string, windowMessageRowList []map[string]string) string {
	for _, messageRow := range windowMessageRowList {
		if messageRow["message_key"] != messageKey {
			continue
		}
		messageText := strings.Join(strings.Fields(messageRow["text"]), " ")
		if len(messageText) > 500 {
			messageText = messageText[:500] + " ..."
		}
		return fmt.Sprintf("%s: %s", messageRow["from"], messageText)
	}
	return ""
}

// artifactTextOf returns the artifact the entry changes.
//
// The artifact follows the phrase: `try muon instead of adamw` changes the
// optimizer of the run, so the text after the phrase names it. When the phrase
// is the last word of the entry, the text before it names the artifact.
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

// buildPaperRecordList returns the papers the chat asks a reader to act on.
func buildPaperRecordList(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int) []ReportEntryRecord {
	entryRecordList := make([]ReportEntryRecord, 0, 128)
	for _, paperRow := range inputTables.PaperRowList {
		saidText := paperRow["said"]
		matchedPhrase := ""
		for _, phrasePatternRecord := range paperAskPhrasePatternRecordList {
			if phrasePatternRecord.PhrasePattern.MatchString(saidText) {
				matchedPhrase = phrasePatternRecord.PhraseText
				break
			}
		}
		if matchedPhrase == "" {
			continue
		}
		entryText := strings.TrimSpace(paperRow["title"])
		if entryText == "" {
			entryText = strings.TrimSpace(paperRow["said"])
		}
		identifierText := "(the table holds no arXiv id and no DOI)"
		if paperRow["arxiv_id"] != "" {
			identifierText = "arXiv:" + paperRow["arxiv_id"]
		} else if paperRow["doi"] != "" {
			identifierText = "doi:" + paperRow["doi"]
		}
		windowRow, windowFound := windowRowByWindowId[paperRow["window_id"]]
		contextText := "   (the window has no row in data/windows.csv)"
		if windowFound {
			contextText = contextTextOfWindow(messageRowListOfWindow(inputTables.MessageRowList,
				messageIndexByKey, windowRow), paperRow["message_key"])
		}
		entryRecordList = append(entryRecordList, ReportEntryRecord{
			EntryText:       entryText,
			WindowId:        paperRow["window_id"],
			MessageKey:      paperRow["message_key"],
			MessageKeyNote:  "table",
			MatchedPhrase:   matchedPhrase,
			AskSentenceText: strings.TrimSpace(paperRow["said"]),
			IdentifierText:  identifierText,
			CarrierText: carrierTextOf(paperRow["message_key"], messageRowListOfWindow(
				inputTables.MessageRowList, messageIndexByKey, windowRow)),
			ContextText: contextText,
		})
	}
	sort.SliceStable(entryRecordList, func(leftIndex, rightIndex int) bool {
		return entryRecordList[leftIndex].MessageKey < entryRecordList[rightIndex].MessageKey
	})
	return entryRecordList
}

// writeReportFile writes 1 report with its count table.
//
// The count table states the count the report holds beside the count the
// source table holds. The stage returns an error when the 2 counts differ, so
// a dropped or invented entry cannot reach a report.
func writeReportFile(projectFolderPath string, reportFileName string, reportSubject string,
	sectionRecordList []ReportSectionRecord) error {
	textBuilder := &strings.Builder{}
	fmt.Fprintf(textBuilder, "%s -- %s\n", reportFileName, reportSubject)
	fmt.Fprintf(textBuilder, "source: data/summary_items.csv, data/windows.csv, data/messages.csv\n")
	fmt.Fprintf(textBuilder, "written by: transcriptextraction directions\n")
	fmt.Fprintf(textBuilder, "\nAn entry shows the message key, the window id, the entry text, and the\nmessages of its window. A message key is <telegram message id>-<yymmdd>.\n")
	fmt.Fprintf(textBuilder, "\n== COUNTS ==\n")
	fmt.Fprintf(textBuilder, "   %-40s %10s %10s\n", "section", "in file", "in source")
	for _, sectionRecord := range sectionRecordList {
		entryCount := len(sectionRecord.EntryRecordList)
		if sectionRecord.SubsetOfSource {
			fmt.Fprintf(textBuilder, "   %-40s %10d %10d  (%s, this section holds a part of it)\n",
				sectionRecord.SectionTitle, entryCount, sectionRecord.FieldCount,
				sectionRecord.FieldName)
			if entryCount > sectionRecord.FieldCount {
				return fmt.Errorf("%s: section %s holds %d entries and %s holds %d",
					reportFileName, sectionRecord.SectionTitle, entryCount,
					sectionRecord.FieldName, sectionRecord.FieldCount)
			}
			continue
		}
		fmt.Fprintf(textBuilder, "   %-40s %10d %10d  (%s)\n", sectionRecord.SectionTitle,
			entryCount, sectionRecord.FieldCount, sectionRecord.FieldName)
		if entryCount != sectionRecord.FieldCount {
			return fmt.Errorf("%s: section %s holds %d entries and %s holds %d",
				reportFileName, sectionRecord.SectionTitle, entryCount,
				sectionRecord.FieldName, sectionRecord.FieldCount)
		}
	}

	for _, sectionRecord := range sectionRecordList {
		fmt.Fprintf(textBuilder, "\n== %s (%d) ==\n", sectionRecord.SectionTitle,
			len(sectionRecord.EntryRecordList))
		for entryIndex, entryRecord := range sectionRecord.EntryRecordList {
			fmt.Fprintf(textBuilder, "\n-- %s entry %06d --\n", sectionRecord.SectionTitle,
				entryIndex+1)
			fmt.Fprintf(textBuilder, "message_key: %s (%s)\n", entryRecord.MessageKey,
				entryRecord.MessageKeyNote)
			fmt.Fprintf(textBuilder, "window_id:   %s\n", entryRecord.WindowId)
			if entryRecord.MatchedPhrase != "" {
				fmt.Fprintf(textBuilder, "matched:     %s\n", entryRecord.MatchedPhrase)
			}
			if entryRecord.ArtifactText != "" {
				fmt.Fprintf(textBuilder, "artifact:    %s\n", entryRecord.ArtifactText)
			}
			if entryRecord.IdentifierText != "" {
				fmt.Fprintf(textBuilder, "identifier:  %s\n", entryRecord.IdentifierText)
			}
			if entryRecord.AskSentenceText != "" {
				fmt.Fprintf(textBuilder, "asked by:    %s\n", entryRecord.AskSentenceText)
			}
			fmt.Fprintf(textBuilder, "entry:       %s\n", entryRecord.EntryText)
			if entryRecord.CauseText != "" {
				fmt.Fprintf(textBuilder, "cause:       %s\n", entryRecord.CauseText)
				fmt.Fprintf(textBuilder, "effect:      %s\n", entryRecord.EffectText)
			}
			if entryRecord.CarrierText != "" {
				fmt.Fprintf(textBuilder, "carrier:     %s\n", entryRecord.CarrierText)
			}
			fmt.Fprintf(textBuilder, "context:\n%s", entryRecord.ContextText)
		}
	}

	outputPath := filepath.Join(projectFolderPath, ReportFolderName, reportFileName)
	if writeError := os.WriteFile(outputPath, []byte(textBuilder.String()), 0o644); writeError != nil {
		return fmt.Errorf("cannot write %s: %w", outputPath, writeError)
	}
	return nil
}

// reportMessageKeyPattern matches a message key where a report prints one: on a
// `message_key:` line, or at the start of a context line.
//
// The pattern is anchored, because an entry text may hold a range of message ids
// such as `714543-714545`, which is not a key.
var reportMessageKeyPattern = regexp.MustCompile(`(?m)^(?:message_key: |   )([0-9]{6,7}-[0-9]{6})\b`)

// CheckMessageKeys reads the 5 reports and prints the count of message keys
// that no message in data/messages.csv carries.
//
// A report entry that names a key no message carries is an invented entry, so
// the check exits non-zero and shows 5 examples.
func CheckMessageKeys(projectFolderPath string) error {
	messageTable, messageError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "messages.csv"))
	if messageError != nil {
		return messageError
	}
	knownKeySet := make(map[string]bool, len(messageTable.RowList))
	for _, messageRow := range messageTable.RowList {
		knownKeySet[messageRow["message_key"]] = true
	}
	reportFileNameList := []string{ReportTopicFileName, ReportTaskFileName,
		ReportVariantFileName, ReportPaperFileName, ReportCausalFileName,
		ResearchItemFileName}
	checkedKeyCount := 0
	unknownKeyCount := 0
	exampleList := make([]string, 0, 5)
	for _, reportFileName := range reportFileNameList {
		reportText, readError := os.ReadFile(
			filepath.Join(projectFolderPath, ReportFolderName, reportFileName))
		if readError != nil {
			return fmt.Errorf("cannot read %s: %w", reportFileName, readError)
		}
		for _, keyMatch := range reportMessageKeyPattern.FindAllStringSubmatch(string(reportText), -1) {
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
	fmt.Printf("%d unknown message keys over %d reports (%d keys checked)\n", unknownKeyCount,
		len(reportFileNameList), checkedKeyCount)
	return nil
}
