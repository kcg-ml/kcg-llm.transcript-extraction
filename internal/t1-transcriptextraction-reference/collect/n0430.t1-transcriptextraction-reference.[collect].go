package collect

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/pattern"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t1-transcriptextraction-reference/kind"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t1-transcriptextraction-reference/refpattern"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t1-transcriptextraction-reference/sentence"
)

// referenceRowCollector accumulates the reference rows of one run.
type referenceRowCollector struct {
	referenceTable    *table.Table
	referenceRowCount int
}

// add appends one reference row, cutting the long columns to the length the
// table states.
func (rowCollector *referenceRowCollector) add(messageRow map[string]string, referenceKind string,
	referenceValue string, referenceLabel string, sentenceText string, contextText string) {
	rowCollector.referenceRowCount++
	rowCollector.referenceTable.AppendRow(map[string]string{
		"ref_id":       fmt.Sprintf("R%06d", rowCollector.referenceRowCount),
		"message_key":  messageRow["message_key"],
		"message_id":   messageRow["message_id"],
		"date":         messageRow["date"],
		"month":        messageRow["month"],
		"from":         messageRow["from"],
		"ref_kind":     referenceKind,
		"ref_value":    pattern.CutRuneText(referenceValue, 300),
		"ref_label":    referenceLabel,
		"sentence":     pattern.CutRuneText(sentenceText, 1000),
		"context":      pattern.CutRuneText(contextText, 600),
		"source_type":  messageRow["source_type"],
		"is_duplicate": pattern.BoolText(messageRow["duplicate_of"] != ""),
		"duplicate_of": messageRow["duplicate_of"],
	})
}

// Run writes data/references.csv from data/messages.csv and
// data/parts_paragraph.csv.
func Run(projectFolderPath string) error {
	dataFolderPath := filepath.Join(projectFolderPath, "data")
	messageTable, readError := table.ReadTable(filepath.Join(dataFolderPath, "messages.csv"))
	if readError != nil {
		return readError
	}
	paragraphTable, paragraphError := table.ReadTable(filepath.Join(dataFolderPath, "parts_paragraph.csv"))
	if paragraphError != nil {
		return paragraphError
	}
	sourceTypeOfMessage := make(map[string]string, len(paragraphTable.RowList))
	for _, partRow := range paragraphTable.RowList {
		sourceTypeOfMessage[partRow["message_key"]] = partRow["source_type"]
	}

	rowCollector := &referenceRowCollector{referenceTable: table.NewTable(kind.ReferenceTableColumnNames)}

	for _, messageRow := range messageTable.RowList {
		text := messageRow["text"]
		if strings.TrimSpace(text) == "" {
			continue
		}
		messageRow["source_type"] = sourceTypeOfMessage[messageRow["message_key"]]
		contextText := pattern.CutRuneText(text, 600)
		sentenceSpanList := sentence.SentenceSpanListOf(text)

		seenUrlSet := make(map[string]bool, 4)
		for _, match := range pattern.UrlPattern.FindAllStringIndex(text, -1) {
			urlText := pattern.CleanUrl(text[match[0]:match[1]])
			if urlText == "" || seenUrlSet[urlText] {
				continue
			}
			seenUrlSet[urlText] = true
			rowCollector.add(messageRow, sentence.UrlKindOf(urlText), urlText, "",
				sentence.SentenceAround(text, match[0]), contextText)
		}

		arxivIdSet := make(map[string]bool, 2)
		for _, match := range pattern.ArxivUrlPattern.FindAllStringSubmatch(text, -1) {
			arxivIdSet[match[1]] = true
		}
		for _, match := range pattern.ArxivBarePattern.FindAllStringSubmatch(text, -1) {
			arxivIdSet[match[1]] = true
		}
		for _, arxivId := range sortedKeys(arxivIdSet) {
			rowCollector.add(messageRow, "paper", "arxiv:"+arxivId, "arxiv", "", contextText)
		}

		for _, match := range pattern.DoiBarePattern.FindAllStringSubmatch(text, -1) {
			rowCollector.add(messageRow, "paper", "doi:"+match[1], "doi", "", contextText)
		}

		messageLineList := strings.Split(text, "\n")
		for messageLineIndex := 0; messageLineIndex+1 < len(messageLineList); messageLineIndex++ {
			titleLine := strings.TrimSpace(messageLineList[messageLineIndex])
			authorLine := strings.TrimSpace(messageLineList[messageLineIndex+1])
			titleWordCount := pattern.WordCount(titleLine)
			if titleWordCount >= 3 && titleWordCount <= 25 &&
				kind.TitleLinePattern.MatchString(titleLine) && kind.AuthorLinePattern.MatchString(authorLine) {
				rowCollector.add(messageRow, "paper", titleLine, "title", authorLine, contextText)
			}
		}

		lowerText := strings.ToLower(text)
		for _, term := range kind.MethodTermList {
			if refpattern.TermPatternOf(strings.ToLower(term)).MatchString(lowerText) {
				rowCollector.add(messageRow, "method", term, "", "", contextText)
			}
		}
		for _, term := range kind.ModelTermList {
			if refpattern.TermPatternOf(strings.ToLower(term)).MatchString(lowerText) {
				rowCollector.add(messageRow, "model", term, "", "", contextText)
			}
		}
		for _, term := range kind.DatasetTermList {
			if refpattern.TermPatternOf(strings.ToLower(term)).MatchString(lowerText) {
				rowCollector.add(messageRow, "dataset", term, "", "", contextText)
			}
		}
		for _, talkSpan := range refpattern.TalkSpanListOf(lowerText) {
			rowCollector.add(messageRow, "talk", text[talkSpan[0]:talkSpan[1]], "",
				sentence.SentenceAround(text, talkSpan[0]), contextText)
		}

		for _, sentenceSpan := range sentenceSpanList {
			sentenceText := sentenceSpan.Text
			wordCount := pattern.WordCount(sentenceText)
			if wordCount < 4 {
				continue
			}
			if refpattern.ExperimentPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "experiment", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
			if refpattern.ReasonPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "reason", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
			if refpattern.ClaimPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "claim", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
			if refpattern.ResultPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "result", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
			if refpattern.SuggestionPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "suggestion", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
			if wordCount >= 6 && refpattern.CausalPattern.MatchString(sentenceText) {
				rowCollector.add(messageRow, "causal", pattern.CutRuneText(sentenceText, 200), "", sentenceText, contextText)
			}
		}
	}

	referenceTablePath := filepath.Join(dataFolderPath, "references.csv")
	if writeError := rowCollector.referenceTable.WriteTable(referenceTablePath); writeError != nil {
		return writeError
	}
	fmt.Printf("wrote %6d references  %s\n", rowCollector.referenceTable.RowCount(),
		table.RelativePath(projectFolderPath, referenceTablePath))
	return nil
}

// sortedKeys returns the keys of a set in sorted order.
func sortedKeys(memberSet map[string]bool) []string {
	keyList := make([]string, 0, len(memberSet))
	for key := range memberSet {
		keyList = append(keyList, key)
	}
	sort.Strings(keyList)
	return keyList
}
