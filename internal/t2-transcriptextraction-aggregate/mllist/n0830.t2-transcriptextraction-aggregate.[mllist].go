package mllist

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
)

// MlListFileName is the file the stage writes at the project root.
//
// The file is a report a reader opens, not a table a stage reads, so it sits
// beside todo.txt and not under data/.
const MlListFileName = "ml-list.txt"

// MlListMessageKeyCap is the number of message keys 1 entry shows.
//
// A method named in 400 windows would push every other entry off the page, so
// an entry shows its first 5 keys and the count of the rest.
const MlListMessageKeyCap = 5

// MlListIdeaFieldNameList is the order of the idea sections of the file.
var MlListIdeaFieldNameList = []string{"PAPERS", "TALKS", "CODE", "METHODS", "MODELS"}

// MlListEntryRecord is 1 entry of the ML list.
//
// EntryText is the name the chat gives the paper, talk, repository, method,
// model, or concept. MessageKeyList holds the messages that name it, and
// HitCount counts the windows that name it.
type MlListEntryRecord struct {
	EntryText      string
	MessageKeyList []string
	HitCount       int
}

// Run writes ml-list.txt at the project root.
func Run(projectFolderPath string) error {
	dataFolderPath := filepath.Join(projectFolderPath, "data")
	ideaEntryTable, ideaError := table.ReadTable(filepath.Join(dataFolderPath, "idea_items.csv"))
	if ideaError != nil {
		return ideaError
	}
	paperTable, paperError := table.ReadTable(filepath.Join(dataFolderPath, "papers.csv"))
	if paperError != nil {
		return paperError
	}
	conceptTable, conceptError := table.ReadTable(filepath.Join(dataFolderPath, "concepts.csv"))
	if conceptError != nil {
		return conceptError
	}

	textBuilder := &strings.Builder{}
	fmt.Fprintf(textBuilder, "%s -- every paper, talk, repository, dataset, method, model, and concept the chat names\n", MlListFileName)
	fmt.Fprintf(textBuilder, "source: data/idea_items.csv, data/papers.csv, data/concepts.csv\n")
	fmt.Fprintf(textBuilder, "written by: transcriptextraction ml-list\n")
	fmt.Fprintf(textBuilder, "\nAn entry is 1 name the chat gives, with the count of windows that name it\nand the message keys that carry it. A message key is <telegram message id>-<yymmdd>.\n")

	for _, fieldName := range MlListIdeaFieldNameList {
		entryRecordList := buildEntryRecordList(ideaEntryTable.RowList, fieldName)
		fmt.Fprintf(textBuilder, "\n== %s (%d) ==\n", fieldName, len(entryRecordList))
		for _, entryRecord := range entryRecordList {
			fmt.Fprintf(textBuilder, "%s  [%d]  %s\n", entryRecord.EntryText,
				entryRecord.HitCount, messageKeyListText(entryRecord.MessageKeyList))
		}
	}

	paperEntryRecordList := buildPaperEntryRecordList(paperTable.RowList)
	fmt.Fprintf(textBuilder, "\n== PAPERS_BY_ID (%d) ==\n", len(paperEntryRecordList))
	for _, entryRecord := range paperEntryRecordList {
		fmt.Fprintf(textBuilder, "%s  [%d]  %s\n", entryRecord.EntryText,
			entryRecord.HitCount, messageKeyListText(entryRecord.MessageKeyList))
	}

	conceptEntryRecordList := buildConceptEntryRecordList(conceptTable.RowList)
	fmt.Fprintf(textBuilder, "\n== CONCEPTS (%d) ==\n", len(conceptEntryRecordList))
	for _, entryRecord := range conceptEntryRecordList {
		fmt.Fprintf(textBuilder, "%s  [%d]  %s\n", entryRecord.EntryText,
			entryRecord.HitCount, messageKeyListText(entryRecord.MessageKeyList))
	}

	outputPath := filepath.Join(projectFolderPath, MlListFileName)
	if writeError := os.WriteFile(outputPath, []byte(textBuilder.String()), 0o644); writeError != nil {
		return fmt.Errorf("cannot write %s: %w", outputPath, writeError)
	}
	fmt.Printf("wrote %s  %d papers, %d concepts\n", MlListFileName,
		len(paperEntryRecordList), len(conceptEntryRecordList))
	return nil
}

// buildEntryRecordList groups the idea rows of 1 field by the name they carry.
//
// The field names the object: PAPERS, TALKS, CODE, METHODS, or MODELS.
func buildEntryRecordList(ideaEntryRowList []map[string]string, fieldName string) []MlListEntryRecord {
	entryRecordByText := make(map[string]*MlListEntryRecord)
	for _, ideaEntryRow := range ideaEntryRowList {
		if ideaEntryRow["field"] != fieldName {
			continue
		}
		entryText := strings.TrimSpace(ideaEntryRow["item_head"])
		if entryText == "" {
			entryText = firstFieldTextOf(ideaEntryRow["item"])
		}
		if entryText == "" {
			continue
		}
		dedupKey := strings.ToLower(entryText)
		entryRecord := entryRecordByText[dedupKey]
		if entryRecord == nil {
			entryRecord = &MlListEntryRecord{EntryText: entryText}
			entryRecordByText[dedupKey] = entryRecord
		}
		entryRecord.HitCount++
		entryRecord.MessageKeyList = appendUniqueMessageKey(entryRecord.MessageKeyList,
			ideaEntryRow["message_key"])
	}
	return sortEntryRecordList(entryRecordByText)
}

// buildPaperEntryRecordList reads the paper table, which holds the arXiv id,
// the DOI, the title, and the message that names the paper.
func buildPaperEntryRecordList(paperRowList []map[string]string) []MlListEntryRecord {
	entryRecordByText := make(map[string]*MlListEntryRecord)
	for _, paperRow := range paperRowList {
		paperIdText := strings.TrimSpace(paperRow["arxiv_id"])
		if paperIdText == "" {
			paperIdText = strings.TrimSpace(paperRow["doi"])
		}
		titleText := strings.TrimSpace(paperRow["title"])
		entryText := titleText
		if paperIdText != "" {
			entryText = paperIdText + "  " + titleText
		}
		if entryText == "" {
			continue
		}
		dedupKey := strings.ToLower(entryText)
		entryRecord := entryRecordByText[dedupKey]
		if entryRecord == nil {
			entryRecord = &MlListEntryRecord{EntryText: entryText}
			entryRecordByText[dedupKey] = entryRecord
		}
		entryRecord.HitCount++
		entryRecord.MessageKeyList = appendUniqueMessageKey(entryRecord.MessageKeyList,
			paperRow["message_key"])
	}
	return sortEntryRecordList(entryRecordByText)
}

// buildConceptEntryRecordList reads the concept table, whose message keys are
// 1 space-separated field.
func buildConceptEntryRecordList(conceptRowList []map[string]string) []MlListEntryRecord {
	entryRecordByText := make(map[string]*MlListEntryRecord)
	for _, conceptRow := range conceptRowList {
		entryText := strings.TrimSpace(conceptRow["concept"])
		if entryText == "" {
			continue
		}
		dedupKey := strings.ToLower(entryText)
		entryRecord := entryRecordByText[dedupKey]
		if entryRecord == nil {
			entryRecord = &MlListEntryRecord{EntryText: entryText}
			entryRecordByText[dedupKey] = entryRecord
		}
		hitCount, _ := strconv.Atoi(conceptRow["hit_count"])
		entryRecord.HitCount += hitCount
		for _, messageKey := range strings.Fields(conceptRow["message_keys"]) {
			entryRecord.MessageKeyList = appendUniqueMessageKey(
				entryRecord.MessageKeyList, messageKey)
		}
	}
	return sortEntryRecordList(entryRecordByText)
}

// sortEntryRecordList sorts by the count of windows, then by the name, so the
// most used entry comes first and the file is stable between runs.
func sortEntryRecordList(entryRecordByText map[string]*MlListEntryRecord) []MlListEntryRecord {
	entryRecordList := make([]MlListEntryRecord, 0, len(entryRecordByText))
	for _, entryRecord := range entryRecordByText {
		entryRecordList = append(entryRecordList, *entryRecord)
	}
	sort.Slice(entryRecordList, func(leftIndex int, rightIndex int) bool {
		leftRecord := entryRecordList[leftIndex]
		rightRecord := entryRecordList[rightIndex]
		if leftRecord.HitCount != rightRecord.HitCount {
			return leftRecord.HitCount > rightRecord.HitCount
		}
		return leftRecord.EntryText < rightRecord.EntryText
	})
	return entryRecordList
}

// appendUniqueMessageKey keeps the message keys in the order the chat names
// them and drops a repeat.
func appendUniqueMessageKey(messageKeyList []string, messageKey string) []string {
	if messageKey == "" {
		return messageKeyList
	}
	for _, knownMessageKey := range messageKeyList {
		if knownMessageKey == messageKey {
			return messageKeyList
		}
	}
	return append(messageKeyList, messageKey)
}

// messageKeyListText shows at most MlListMessageKeyCap keys and states how
// many it hid.
func messageKeyListText(messageKeyList []string) string {
	if len(messageKeyList) == 0 {
		return "no message key"
	}
	shownMessageKeyList := messageKeyList
	hiddenCount := 0
	if len(messageKeyList) > MlListMessageKeyCap {
		shownMessageKeyList = messageKeyList[:MlListMessageKeyCap]
		hiddenCount = len(messageKeyList) - MlListMessageKeyCap
	}
	text := strings.Join(shownMessageKeyList, " ")
	if hiddenCount > 0 {
		text = fmt.Sprintf("%s +%d", text, hiddenCount)
	}
	return text
}

// firstFieldTextOf returns the first `|`-separated field of the `item`
// column of 1 idea entry row.
func firstFieldTextOf(entryColumnText string) string {
	fieldList := strings.Split(entryColumnText, "|")
	return strings.TrimSpace(fieldList[0])
}
