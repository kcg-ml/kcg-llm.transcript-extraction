package index

import (
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/pattern"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-aggregate/parse"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-aggregate/rollup"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/window"
)

// IndexTableColumnNames are the columns of data/index.csv.
var IndexTableColumnNames = []string{"index_id", "window_id", "window_kind",
	"month", "first_message_key", "last_message_key", "field", "item",
	"item_head"}

// IndexMessageTableColumnNames are the columns of data/index_messages.csv.
var IndexMessageTableColumnNames = []string{"message_key", "date", "month",
	"from", "word_len", "url_count", "arxiv_ids", "ref_count", "ref_kinds",
	"w10_window", "is_duplicate", "text_head"}

// IndexTermTableColumnNames are the columns of data/index_terms.csv.
var IndexTermTableColumnNames = []string{"term", "hit_count", "fields", "months",
	"month_count", "windows", "window_count"}

// buildIndexTableList writes the 3 index tables and returns the flat index
// table, so the photo stage can append its rows.
func buildIndexTableList(projectFolderPath string, windowSummaryRecordList []parse.WindowSummaryRecord,
	summaryFieldEntryRecordList []parse.SummaryFieldEntryRecord) (*table.Table, error) {
	dataFolderPath := filepath.Join(projectFolderPath, "data")
	messageTable, readError := table.ReadTable(filepath.Join(dataFolderPath, "messages.csv"))
	if readError != nil {
		return nil, readError
	}
	referenceTable, referenceError := table.ReadTable(
		filepath.Join(dataFolderPath, "references.csv"))
	if referenceError != nil {
		return nil, referenceError
	}
	referenceListOfMessage := make(map[string][]map[string]string, len(referenceTable.RowList))
	for _, referenceRow := range referenceTable.RowList {
		messageKey := referenceRow["message_key"]
		referenceListOfMessage[messageKey] = append(referenceListOfMessage[messageKey], referenceRow)
	}

	w10WindowOfMessage := make(map[string]string, len(messageTable.RowList))
	for _, windowSummaryRecord := range windowSummaryRecordList {
		if windowSummaryRecord.WindowKind != window.WindowKindOf10Messages {
			continue
		}
		for _, messageRow := range messageTable.RowList {
			messageKey := messageRow["message_key"]
			if messageKey >= windowSummaryRecord.FirstMessageKey && messageKey <= windowSummaryRecord.LastMessageKey {
				w10WindowOfMessage[messageKey] = windowSummaryRecord.WindowId
			}
		}
	}

	indexMessageTable := table.NewTable(IndexMessageTableColumnNames)
	for _, messageRow := range messageTable.RowList {
		messageKey := messageRow["message_key"]
		referenceRowList := referenceListOfMessage[messageKey]
		kindCountOfName := make(map[string]int, 8)
		for _, referenceRow := range referenceRowList {
			kindCountOfName[referenceRow["ref_kind"]]++
		}
		kindNameList := make([]string, 0, len(kindCountOfName))
		for kindName := range kindCountOfName {
			kindNameList = append(kindNameList, kindName)
		}
		sort.Strings(kindNameList)
		kindTextList := make([]string, 0, len(kindNameList))
		for _, kindName := range kindNameList {
			kindTextList = append(kindTextList, fmt.Sprintf("%s=%d", kindName, kindCountOfName[kindName]))
		}
		textHead := strings.ReplaceAll(pattern.CutRuneText(messageRow["text"], 200), "\n", " ")
		indexMessageTable.AppendRow(map[string]string{
			"message_key":  messageKey,
			"date":         messageRow["date"],
			"month":        messageRow["month"],
			"from":         messageRow["from"],
			"word_len":     messageRow["word_len"],
			"url_count":    messageRow["url_count"],
			"arxiv_ids":    messageRow["arxiv_ids"],
			"ref_count":    strconv.Itoa(len(referenceRowList)),
			"ref_kinds":    strings.Join(kindTextList, " "),
			"w10_window":   w10WindowOfMessage[messageKey],
			"is_duplicate": pattern.BoolText(messageRow["duplicate_of"] != ""),
			"text_head":    textHead,
		})
	}
	if writeError := parse.WriteTableFile(projectFolderPath, "index_messages.csv", indexMessageTable); writeError != nil {
		return nil, writeError
	}

	termHitRecordOfName := make(map[string]*termHitRecord, len(summaryFieldEntryRecordList))
	for _, summaryFieldEntryRecord := range summaryFieldEntryRecordList {
		termName := strings.ToLower(summaryFieldEntryRecord.SummaryFieldEntryHeadText)
		if termName == "" {
			continue
		}
		termHit, isKnown := termHitRecordOfName[termName]
		if !isKnown {
			termHit = &termHitRecord{
				windowSet: make(map[string]bool, 8),
				monthSet:  make(map[string]bool, 8),
				fieldSet:  make(map[string]bool, 4),
			}
			termHitRecordOfName[termName] = termHit
		}
		termHit.windowSet[summaryFieldEntryRecord.WindowId] = true
		termHit.monthSet[summaryFieldEntryRecord.Month] = true
		termHit.fieldSet[summaryFieldEntryRecord.FieldName] = true
		termHit.hitCount++
	}
	termNameList := make([]string, 0, len(termHitRecordOfName))
	for termName := range termHitRecordOfName {
		termNameList = append(termNameList, termName)
	}
	sort.Slice(termNameList, func(leftIndex int, rightIndex int) bool {
		leftCount := termHitRecordOfName[termNameList[leftIndex]].hitCount
		rightCount := termHitRecordOfName[termNameList[rightIndex]].hitCount
		if leftCount != rightCount {
			return leftCount > rightCount
		}
		return termNameList[leftIndex] < termNameList[rightIndex]
	})
	indexTermTable := table.NewTable(IndexTermTableColumnNames)
	for _, termName := range termNameList {
		termHit := termHitRecordOfName[termName]
		windowNameList := sortedSetKeys(termHit.windowSet)
		shownWindowList := windowNameList
		if len(shownWindowList) > 40 {
			shownWindowList = shownWindowList[:40]
		}
		indexTermTable.AppendRow(map[string]string{
			"term":         termName,
			"hit_count":    strconv.Itoa(termHit.hitCount),
			"fields":       strings.Join(sortedSetKeys(termHit.fieldSet), " "),
			"months":       strings.Join(sortedSetKeys(termHit.monthSet), " "),
			"month_count":  strconv.Itoa(len(termHit.monthSet)),
			"windows":      strings.Join(shownWindowList, " "),
			"window_count": strconv.Itoa(len(termHit.windowSet)),
		})
	}
	if writeError := parse.WriteTableFile(projectFolderPath, "index_terms.csv", indexTermTable); writeError != nil {
		return nil, writeError
	}

	windowSummaryRecordOfWindowId := make(map[string]parse.WindowSummaryRecord, len(windowSummaryRecordList))
	for _, windowSummaryRecord := range windowSummaryRecordList {
		windowSummaryRecordOfWindowId[windowSummaryRecord.WindowId] = windowSummaryRecord
	}
	indexTable := table.NewTable(IndexTableColumnNames)
	for _, summaryFieldEntryRecord := range summaryFieldEntryRecordList {
		windowSummaryRecord := windowSummaryRecordOfWindowId[summaryFieldEntryRecord.WindowId]
		indexTable.AppendRow(map[string]string{
			"index_id":          fmt.Sprintf("I%06d", indexTable.RowCount()+1),
			"window_id":         summaryFieldEntryRecord.WindowId,
			"window_kind":       summaryFieldEntryRecord.WindowKind,
			"month":             summaryFieldEntryRecord.Month,
			"first_message_key": windowSummaryRecord.FirstMessageKey,
			"last_message_key":  windowSummaryRecord.LastMessageKey,
			"field":             summaryFieldEntryRecord.FieldName,
			"item":              summaryFieldEntryRecord.SummaryFieldEntryText,
			"item_head":         summaryFieldEntryRecord.SummaryFieldEntryHeadText,
		})
	}
	if writeError := parse.WriteTableFile(projectFolderPath, "index.csv", indexTable); writeError != nil {
		return nil, writeError
	}
	return indexTable, nil
}

// termHitRecord holds the windows, months, and fields one term hits.
type termHitRecord struct {
	windowSet map[string]bool
	monthSet  map[string]bool
	fieldSet  map[string]bool
	hitCount  int
}

// sortedSetKeys returns the keys of a set in sorted order.
func sortedSetKeys(memberSet map[string]bool) []string {
	keyList := make([]string, 0, len(memberSet))
	for key := range memberSet {
		keyList = append(keyList, key)
	}
	sort.Strings(keyList)
	return keyList
}

// Run writes the summary tables, the rollup prompts, and the index tables.
func Run(projectFolderPath string) error {
	windowSummaryRecordList, summaryFieldEntryRecordList, loadError := parse.LoadSummaryRecordList(projectFolderPath)
	if loadError != nil {
		return loadError
	}
	if len(windowSummaryRecordList) == 0 {
		return fmt.Errorf("no model answers in model-answer/; run the job runner first")
	}

	summaryTable := table.NewTable(parse.SummaryTableColumnNames)
	for _, windowSummaryRecord := range windowSummaryRecordList {
		summaryTable.AppendRow(parse.SummaryRowOf(windowSummaryRecord))
	}
	if writeError := parse.WriteTableFile(projectFolderPath, "summaries.csv", summaryTable); writeError != nil {
		return writeError
	}

	summaryFieldEntryTable := table.NewTable(parse.SummaryFieldEntryTableColumnNames)
	for _, summaryFieldEntryRecord := range summaryFieldEntryRecordList {
		summaryFieldEntryTable.AppendRow(map[string]string{
			"window_id":   summaryFieldEntryRecord.WindowId,
			"window_kind": summaryFieldEntryRecord.WindowKind,
			"month":       summaryFieldEntryRecord.Month,
			"field":       summaryFieldEntryRecord.FieldName,
			"item_index":  strconv.Itoa(summaryFieldEntryRecord.SummaryFieldEntryIndex),
			"item":        summaryFieldEntryRecord.SummaryFieldEntryText,
			"item_head":   summaryFieldEntryRecord.SummaryFieldEntryHeadText,
		})
	}
	if writeError := parse.WriteTableFile(projectFolderPath, "summary_items.csv", summaryFieldEntryTable); writeError != nil {
		return writeError
	}

	windowRowList, rollupError := rollup.BuildRollupPromptList(projectFolderPath, windowSummaryRecordList)
	if rollupError != nil {
		return rollupError
	}
	addedCount, appendError := table.AppendRowsToTable(
		filepath.Join(projectFolderPath, "data", "windows.csv"), windowRowList)
	if appendError != nil {
		return appendError
	}
	fmt.Printf("wrote %6d rollup prompts  prompts/%s*.txt (%d new windows)\n",
		len(windowRowList), window.WindowKindOfWholeChat+"-", addedCount)
	if addedCount > 0 {
		fmt.Printf("run the rollups with: transcriptextraction job --job %s\n",
			window.WindowKindOfWholeChat)
	}

	// A group that answered in parts needs a merge prompt under its own id, so
	// the whole chat keeps 1 summary per group. The merge is written only when
	// every part has an answer, so the stage never asks for a merge of a part
	// that does not exist yet.
	mergeRowList, mergeError := rollup.BuildRollupMergePromptList(projectFolderPath, windowRowList)
	if mergeError != nil {
		fmt.Printf("no merge prompt written yet: %v\n", mergeError)
	} else if len(mergeRowList) > 0 {
		// A merge row replaces the row of the group it merges, because that
		// row still describes the oversized prompt the parts replaced. The
		// id is the same, so the table keeps one row per group.
		mergeRowOfId := make(map[string]map[string]string, len(mergeRowList))
		for _, mergeRow := range mergeRowList {
			mergeRowOfId[mergeRow["window_id"]] = mergeRow
		}
		windowTable, windowReadError := table.ReadTable(
			filepath.Join(projectFolderPath, "data", "windows.csv"))
		if windowReadError != nil {
			return windowReadError
		}
		replacedCount := 0
		appendedCount := 0
		for rowIndex, windowRow := range windowTable.RowList {
			mergeRow, mergeFound := mergeRowOfId[windowRow["window_id"]]
			if !mergeFound {
				continue
			}
			windowTable.RowList[rowIndex] = mergeRow
			delete(mergeRowOfId, windowRow["window_id"])
			replacedCount++
		}
		// A merge node of a split group is a new id, so it is appended. Only
		// the group's own id replaces the row it supersedes.
		appendedIdList := make([]string, 0, len(mergeRowOfId))
		for mergeId := range mergeRowOfId {
			appendedIdList = append(appendedIdList, mergeId)
		}
		sort.Strings(appendedIdList)
		for _, mergeId := range appendedIdList {
			windowTable.AppendRow(mergeRowOfId[mergeId])
			appendedCount++
		}
		if writeError := windowTable.WriteTable(
			filepath.Join(projectFolderPath, "data", "windows.csv")); writeError != nil {
			return writeError
		}
		fmt.Printf("wrote %6d merge prompts   prompts/%s*.txt (%d rows replaced, %d appended)\n",
			len(mergeRowList), window.WindowKindOfWholeChat+"-", replacedCount, appendedCount)
		windowRowList = append(windowRowList, mergeRowList...)
	}

	rollupRecordList := make([]parse.WindowSummaryRecord, 0, len(windowRowList))
	for _, windowRow := range windowRowList {
		windowId := windowRow["window_id"]
		answerText, answerError := parse.ReadAnswerText(projectFolderPath, windowId)
		if answerError != nil {
			continue
		}
		messageCount, _ := strconv.Atoi(windowRow["message_count"])
		rollupRecordList = append(rollupRecordList, parse.WindowSummaryRecord{
			WindowId:         windowId,
			WindowKind:       window.WindowKindOfWholeChat,
			Month:            windowRow["month"],
			FirstMessageKey:  windowRow["first_message_key"],
			LastMessageKey:   windowRow["last_message_key"],
			MessageCount:     messageCount,
			AnswerCharCount:  len(answerText),
			FieldValueOfName: parse.ParseAnswer(answerText),
		})
	}
	if len(rollupRecordList) > 0 {
		rollupTable := table.NewTable(parse.SummaryTableColumnNames)
		for _, rollupSummaryRecord := range rollupRecordList {
			rollupTable.AppendRow(parse.SummaryRowOf(rollupSummaryRecord))
		}
		if writeError := parse.WriteTableFile(projectFolderPath, "summary_rollup.csv", rollupTable); writeError != nil {
			return writeError
		}
	}

	_, indexError := buildIndexTableList(projectFolderPath, windowSummaryRecordList, summaryFieldEntryRecordList)
	return indexError
}
