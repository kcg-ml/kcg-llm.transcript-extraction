package parse

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/prompt"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/window"
)

// SummaryFieldEntryRecord is one entry of one summary field.
type SummaryFieldEntryRecord struct {
	WindowId                  string
	WindowKind                string
	Month                     string
	FieldName                 string
	SummaryFieldEntryIndex    int
	SummaryFieldEntryText     string
	SummaryFieldEntryHeadText string
}

// SummaryFieldEntrySeparatorText separates the entries of one summary field.
const SummaryFieldEntrySeparatorText = ";;"

// AnswerFieldLinePattern matches one `FIELD: value` line of a model answer.
var AnswerFieldLinePattern = regexp.MustCompile(`^\s*\**([A-Z]+)\**\s*:\s*(.*)$`)

// SummaryTableColumnNames are the columns of data/summaries.csv and
// data/summary_rollup.csv.
var SummaryTableColumnNames = []string{"window_id", "window_kind", "month",
	"first_message_key", "last_message_key", "message_count", "answer_chars",
	"topics", "papers", "talks", "code", "methods", "models", "experiments",
	"results", "reasons", "causal", "claims", "open", "suggestions", "quotes"}

// SummaryFieldEntryTableColumnNames are the columns of data/summary_items.csv.
var SummaryFieldEntryTableColumnNames = []string{"window_id", "window_kind", "month",
	"field", "item_index", "item", "item_head"}

// ParseAnswer returns the 14 field values of one model answer.
func ParseAnswer(answerText string) map[string]string {
	fieldValueOfName := make(map[string]string, len(prompt.SummaryFieldList))
	for _, fieldName := range prompt.SummaryFieldList {
		fieldValueOfName[fieldName] = ""
	}
	for _, answerLineText := range strings.Split(answerText, "\n") {
		match := AnswerFieldLinePattern.FindStringSubmatch(answerLineText)
		if match == nil {
			continue
		}
		if _, isKnownField := fieldValueOfName[match[1]]; isKnownField {
			fieldValueOfName[match[1]] = strings.TrimSpace(match[2])
		}
	}
	return fieldValueOfName
}

// splitSummaryFieldEntryList returns the entries of one summary field value.
func splitSummaryFieldEntryList(fieldValue string) []string {
	trimmedValue := strings.TrimSpace(fieldValue)
	if trimmedValue == "" {
		return nil
	}
	lowerValue := strings.ToLower(trimmedValue)
	if lowerValue == "none" || lowerValue == "n/a" || lowerValue == "-" {
		return nil
	}
	summaryFieldEntryTextList := make([]string, 0, 8)
	for _, rawSummaryFieldEntryText := range strings.Split(trimmedValue, SummaryFieldEntrySeparatorText) {
		summaryFieldEntryText := strings.Trim(rawSummaryFieldEntryText, " .")
		if summaryFieldEntryText == "" || strings.ToLower(summaryFieldEntryText) == "none" {
			continue
		}
		summaryFieldEntryTextList = append(summaryFieldEntryTextList, summaryFieldEntryText)
	}
	return summaryFieldEntryTextList
}

// entryHeadOfSummaryFieldEntryText returns the name part of an entry, before its `|` explanation.
func entryHeadOfSummaryFieldEntryText(summaryFieldEntryText string) string {
	headText := strings.TrimSpace(strings.SplitN(summaryFieldEntryText, "|", 2)[0])
	if len(headText) > 120 {
		headText = headText[:120]
	}
	return headText
}

// LoadSummaryRecordList reads the answers of the w10, w100, and month windows.
func LoadSummaryRecordList(projectFolderPath string) ([]WindowSummaryRecord, []SummaryFieldEntryRecord, error) {
	windowTable, readError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "windows.csv"))
	if readError != nil {
		return nil, nil, readError
	}
	windowIdList := make([]string, 0, len(windowTable.RowList))
	windowRowOfId := make(map[string]map[string]string, len(windowTable.RowList))
	for _, windowRow := range windowTable.RowList {
		windowId := windowRow["window_id"]
		if windowRow["window_kind"] == window.WindowKindOfWholeChat {
			continue
		}
		windowIdList = append(windowIdList, windowId)
		windowRowOfId[windowId] = windowRow
	}
	sort.Strings(windowIdList)

	summaryRecordList := make([]WindowSummaryRecord, 0, len(windowIdList))
	summaryFieldEntryRecordList := make([]SummaryFieldEntryRecord, 0, len(windowIdList)*8)
	for _, windowId := range windowIdList {
		answerText, answerError := ReadAnswerText(projectFolderPath, windowId)
		if answerError != nil {
			continue
		}
		windowRow := windowRowOfId[windowId]
		fieldValueOfName := ParseAnswer(answerText)
		messageCount, _ := strconv.Atoi(windowRow["message_count"])
		summaryRecordList = append(summaryRecordList, WindowSummaryRecord{
			WindowId:         windowId,
			WindowKind:       windowRow["window_kind"],
			Month:            windowRow["month"],
			FirstMessageKey:  windowRow["first_message_key"],
			LastMessageKey:   windowRow["last_message_key"],
			MessageCount:     messageCount,
			AnswerCharCount:  len(answerText),
			FieldValueOfName: fieldValueOfName,
		})
		for _, fieldName := range prompt.SummaryFieldList {
			for summaryFieldEntryIndex, summaryFieldEntryText := range splitSummaryFieldEntryList(fieldValueOfName[fieldName]) {
				summaryFieldEntryRecordList = append(summaryFieldEntryRecordList, SummaryFieldEntryRecord{
					WindowId:                  windowId,
					WindowKind:                windowRow["window_kind"],
					Month:                     windowRow["month"],
					FieldName:                 strings.ToLower(fieldName),
					SummaryFieldEntryIndex:    summaryFieldEntryIndex,
					SummaryFieldEntryText:     summaryFieldEntryText,
					SummaryFieldEntryHeadText: entryHeadOfSummaryFieldEntryText(summaryFieldEntryText),
				})
			}
		}
	}
	return summaryRecordList, summaryFieldEntryRecordList, nil
}

// ReadAnswerText returns the answer of one window, from the durable job folder
// first and from the flat answer folder second.
func ReadAnswerText(projectFolderPath string, windowId string) (string, error) {
	candidatePathList := []string{
		filepath.Join(projectFolderPath, "model-answer", "job",
			jobNameOfWindowId(windowId), "done", windowId+".txt"),
		filepath.Join(projectFolderPath, "model-answer", windowId+".txt"),
	}
	for _, candidatePath := range candidatePathList {
		answerBytes, readError := os.ReadFile(candidatePath)
		if readError == nil {
			return string(answerBytes), nil
		}
	}
	return "", fmt.Errorf("no answer for window %s", windowId)
}

// jobNameOfWindowId returns the durable job that answers a window kind.
//
// The 3 rollup levels all answer with the whole-chat job, because each one
// rolls the summaries below it into the one summary of the chat.
func jobNameOfWindowId(windowId string) string {
	switch {
	case strings.HasPrefix(windowId, window.WindowKindOf10Messages+"-"):
		return window.WindowKindOf10Messages
	case strings.HasPrefix(windowId, window.WindowKindOf100Messages+"-"):
		return window.WindowKindOf100Messages
	case strings.HasPrefix(windowId, window.WindowKindOfOneMonth+"-"):
		return window.WindowKindOfOneMonth
	case strings.HasPrefix(windowId, window.WindowKindOfWholeChat+"-"):
		return window.WindowKindOfWholeChat
	}
	return window.WindowKindOf10Messages
}

// SummaryRowOf returns the table row of one window summary record.
func SummaryRowOf(windowSummaryRecord WindowSummaryRecord) map[string]string {
	row := map[string]string{
		"window_id":         windowSummaryRecord.WindowId,
		"window_kind":       windowSummaryRecord.WindowKind,
		"month":             windowSummaryRecord.Month,
		"first_message_key": windowSummaryRecord.FirstMessageKey,
		"last_message_key":  windowSummaryRecord.LastMessageKey,
		"message_count":     strconv.Itoa(windowSummaryRecord.MessageCount),
		"answer_chars":      strconv.Itoa(windowSummaryRecord.AnswerCharCount),
	}
	for _, fieldName := range prompt.SummaryFieldList {
		row[strings.ToLower(fieldName)] = windowSummaryRecord.FieldValueOfName[fieldName]
	}
	return row
}

// WriteTableFile writes one table into the data folder and prints its row count.
func WriteTableFile(projectFolderPath string, tableName string, summaryTable *table.Table) error {
	tablePath := filepath.Join(projectFolderPath, "data", tableName)
	if writeError := summaryTable.WriteTable(tablePath); writeError != nil {
		return writeError
	}
	fmt.Printf("wrote %6d rows  %s\n", summaryTable.RowCount(),
		table.RelativePath(projectFolderPath, tablePath))
	return nil
}
