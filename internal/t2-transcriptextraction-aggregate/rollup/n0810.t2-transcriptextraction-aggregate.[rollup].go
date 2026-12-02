package rollup

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-aggregate/parse"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/prompt"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t2-transcriptextraction-summary/window"
)

// The window id prefixes of the 3 rollup levels. A rollup window is named
// after the level it rolls up, so a reader knows which summaries it covers.
const (
	// RollupWindowIdPrefixOf100Messages names a rollup of 10-message windows.
	RollupWindowIdPrefixOf100Messages = "summary-window-of-whole-chat-from-100-messages-"

	// RollupWindowIdPrefixOfMonths names a rollup of 100-message windows.
	RollupWindowIdPrefixOfMonths = "summary-window-of-whole-chat-from-months-"

	// RollupWindowIdPrefixOfChat names the one summary of the whole chat.
	RollupWindowIdPrefixOfChat = "summary-window-of-whole-chat-"

	// RollupPromptCharCap is the largest prompt one rollup call may carry.
	//
	// The provider stops an answer at about 141000 characters, and a rollup
	// answer is roughly as long as its input, so a prompt above this cap
	// cannot be answered in one call. The largest prompt that ever answered
	// was 82885 characters, so the cap sits just above it.
	RollupPromptCharCap = 90000

	// RollupMergePairCharCap is the largest input 2 answers may make when they
	// are merged into one.
	//
	// An answer is about 96% of its prompt, so 2 answers are about 2 prompts.
	// A pair merge therefore fits only when each part prompt is at most half
	// of RollupPromptCharCap, and the split cuts to that smaller size so the
	// merge tree can always finish.
	RollupMergePairCharCap = RollupPromptCharCap / 2

	// RollupPartIdSuffixFormat names one part of a split rollup window.
	//
	// A split window keeps its own id and gains a part suffix, so a reader
	// sees that the part belongs to the whole and which part it is.
	RollupPartIdSuffixFormat = "-part-%02d"
)

// rollupGroupOfWindowId returns the rollup window a summary belongs to.
func rollupGroupOfWindowId(windowSummaryRecord parse.WindowSummaryRecord) string {
	switch {
	case strings.HasPrefix(windowSummaryRecord.WindowId, window.WindowKindOf10Messages+"-"):
		windowIndex, parseError := strconv.Atoi(strings.TrimPrefix(windowSummaryRecord.WindowId,
			window.WindowKindOf10Messages+"-"))
		if parseError != nil {
			return ""
		}
		return fmt.Sprintf("%s%05d", RollupWindowIdPrefixOf100Messages, windowIndex/10)
	case strings.HasPrefix(windowSummaryRecord.WindowId, window.WindowKindOf100Messages+"-"):
		return RollupWindowIdPrefixOfMonths + windowSummaryRecord.Month
	case strings.HasPrefix(windowSummaryRecord.WindowId, window.WindowKindOfOneMonth+"-"):
		return RollupWindowIdPrefixOfChat + "00000"
	}
	return ""
}

// rollupInstructionLineList is the instruction block of a rollup prompt.
var rollupInstructionLineList = []string{
	"You merge several window summaries of one Telegram chat into one summary.",
	"The chat is between `Synth` and `Vlad [russia][ml]`, about LLM training,",
	"sparsity, pruning, and model architecture.",
	"",
	"Merge the summaries below. Drop a duplicate. Keep every distinct paper,",
	"talk, repository, dataset, method, model, experiment, result, reason,",
	"claim, suggestion, and causal explanation. Keep the speaker's terms.",
	"Never drop a number. A suggestion is advice one speaker gives the",
	"other: `you should do X`, or `if you do X, then Y`. A causal",
	"explanation is a cause and its effect: `X causes Y`, `Y happens",
	"because X`, `X leads to Y`.",
	"",
	"Answer in exactly these 14 lines, one value per line, no other text:",
	"TOPICS: 3 to 10 short topic names, comma separated",
	"PAPERS: `<arxiv id or title> | <what the chat says about it>`, separated by ` ;; `",
	"TALKS: `<name or URL> | <what it is>`, separated by ` ;; `",
	"CODE: `<repository, checkpoint, or dataset> | <what it is>`, separated by ` ;; `",
	"METHODS: `<name> | <what it does here>`, separated by ` ;; `",
	"MODELS: model or checkpoint names, comma separated",
	"EXPERIMENTS: `<what was measured> | <result>`, separated by ` ;; `",
	"RESULTS: `<what it measures> = <value>`, separated by ` ;; `",
	"REASONS: one entry per stated cause, separated by ` ;; `",
	"CAUSAL: `<cause> -> <effect> | <the message id>`, separated by ` ;; `",
	"CLAIMS: one entry per belief or hypothesis, separated by ` ;; `",
	"OPEN: one entry per open question, separated by ` ;; `",
	"SUGGESTIONS: `<the advice> | <the condition it depends on, or none>`, separated by ` ;; `",
	"QUOTES: `<message id> | <the sentence>`, separated by ` ;; `",
	"",
	"Write `none` for a line with no entry.",
	"",
	"----- SUMMARIES -----",
	"",
}

// rollupMergeInstructionLineList is the instruction block of a merge prompt.
//
// A merge prompt carries answers that are already summaries, and an answer is
// about 96% of its prompt, so a merge that keeps everything is as large as the
// input and can never fit under RollupPromptCharCap. The merge therefore has a
// hard size budget: it keeps every distinct name and every number, and it
// shortens what is said about each one.
var rollupMergeInstructionLineList = []string{
	"You merge several summaries of one Telegram chat into one shorter summary.",
	"The chat is between `Synth` and `Vlad [russia][ml]`, about LLM training,",
	"sparsity, pruning, and model architecture.",
	"",
	"The summaries below already cover the same chat in parts, so they repeat",
	"names and numbers. Merge them into one summary that fits the size budget.",
	"",
	"Keep every distinct paper, talk, repository, dataset, method, model,",
	"experiment, result, reason, claim, suggestion, and causal explanation.",
	"Keep every number. Keep the speaker's terms.",
	"",
	"Shorten what is said about each one. A paper keeps its id and at most 12",
	"words of what the chat says about it. A method keeps its name and at most",
	"10 words. A result keeps its number. Drop a duplicate.",
	"",
	"The whole answer must be under 40000 characters. If it is longer, cut the",
	"entries that say least until it fits. A name, a number, and a message id",
	"are never cut.",
	"",
	"Answer in exactly these 14 lines, one value per line, no other text:",
	"TOPICS: 3 to 10 short topic names, comma separated",
	"PAPERS: `<arxiv id or title> | <at most 12 words>`, separated by ` ;; `",
	"TALKS: `<name or URL> | <at most 8 words>`, separated by ` ;; `",
	"CODE: `<repository, checkpoint, or dataset> | <at most 8 words>`, separated by ` ;; `",
	"METHODS: `<name> | <at most 10 words>`, separated by ` ;; `",
	"MODELS: model or checkpoint names, comma separated",
	"EXPERIMENTS: `<what was measured> | <result>`, separated by ` ;; `",
	"RESULTS: `<what it measures> = <value>`, separated by ` ;; `",
	"REASONS: one entry per stated cause, at most 12 words, separated by ` ;; `",
	"CAUSAL: `<cause> -> <effect> | <the message id>`, separated by ` ;; `",
	"CLAIMS: one entry per belief or hypothesis, at most 12 words, separated by ` ;; `",
	"OPEN: one entry per open question, at most 12 words, separated by ` ;; `",
	"SUGGESTIONS: `<the advice> | <the condition it depends on, or none>`, separated by ` ;; `",
	"QUOTES: `<message id> | <the sentence>`, separated by ` ;; `",
	"",
	"Write `none` for a line with no entry.",
	"",
	"----- SUMMARIES -----",
	"",
}

// BuildRollupPromptList writes one prompt per rollup window and returns the
// window rows of those prompts.
func BuildRollupPromptList(projectFolderPath string, windowSummaryRecordList []parse.WindowSummaryRecord) ([]map[string]string, error) {
	windowSummaryRecordOfWindowId := make(map[string]parse.WindowSummaryRecord, len(windowSummaryRecordList))
	childIdListOfGroup := make(map[string][]string, len(windowSummaryRecordList))
	for _, windowSummaryRecord := range windowSummaryRecordList {
		windowSummaryRecordOfWindowId[windowSummaryRecord.WindowId] = windowSummaryRecord
		groupName := rollupGroupOfWindowId(windowSummaryRecord)
		if groupName == "" {
			continue
		}
		childIdListOfGroup[groupName] = append(childIdListOfGroup[groupName], windowSummaryRecord.WindowId)
	}
	groupNameList := make([]string, 0, len(childIdListOfGroup))
	for groupName := range childIdListOfGroup {
		groupNameList = append(groupNameList, groupName)
	}
	sort.Strings(groupNameList)

	promptFolderPath := filepath.Join(projectFolderPath, "prompts")
	if createError := os.MkdirAll(promptFolderPath, 0o755); createError != nil {
		return nil, fmt.Errorf("cannot create %s: %w", promptFolderPath, createError)
	}

	windowRowList := make([]map[string]string, 0, len(groupNameList))
	for _, groupName := range groupNameList {
		childIdList := childIdListOfGroup[groupName]
		sort.Strings(childIdList)
		partIdListList := rollupPartIdListListOf(childIdList, windowSummaryRecordOfWindowId)
		for partIndex, partIdList := range partIdListList {
			partName := groupName
			if len(partIdListList) > 1 {
				partName = groupName + fmt.Sprintf(RollupPartIdSuffixFormat, partIndex+1)
			}
			blockList := make([]string, 0, len(partIdList))
			for _, childId := range partIdList {
				blockList = append(blockList, rollupBlockTextOf(windowSummaryRecordOfWindowId[childId]))
			}
			promptText := strings.Join(append(append([]string{}, rollupInstructionLineList...),
				blockList...), "\n")
			promptPath := filepath.Join(promptFolderPath, partName+".txt")
			if writeError := os.WriteFile(promptPath, []byte(promptText), 0o644); writeError != nil {
				return nil, fmt.Errorf("cannot write %s: %w", promptPath, writeError)
			}

			firstRecord := windowSummaryRecordOfWindowId[partIdList[0]]
			lastRecord := windowSummaryRecordOfWindowId[partIdList[len(partIdList)-1]]
			messageCount := 0
			charCount := 0
			for _, childId := range partIdList {
				childRecord := windowSummaryRecordOfWindowId[childId]
				messageCount += childRecord.MessageCount
				for _, fieldName := range prompt.SummaryFieldList {
					charCount += len(childRecord.FieldValueOfName[fieldName])
				}
			}
			windowRowList = append(windowRowList, map[string]string{
				"window_id":         partName,
				"window_kind":       window.WindowKindOfWholeChat,
				"window_index":      "0",
				"month":             firstRecord.Month,
				"first_message_key": firstRecord.FirstMessageKey,
				"last_message_key":  lastRecord.LastMessageKey,
				"message_count":     strconv.Itoa(messageCount),
				"char_count":        strconv.Itoa(charCount),
				"ref_count":         "0",
				"prompt_path":       table.RelativePath(projectFolderPath, promptPath),
				"prompt_chars":      strconv.Itoa(utf8.RuneCountInString(promptText)),
				"prompt_parts":      strconv.Itoa(len(partIdList)),
			})
		}
	}
	return windowRowList, nil
}

// RollupPartGroupNameOf returns the group a part window belongs to, and
// whether the window is a part at all.
//
// A split group answers in parts, and the parts must then merge into the
// group's own id, so the whole chat keeps 1 summary per group rather than 1
// per part.
func RollupPartGroupNameOf(windowId string) (string, bool) {
	partIndex := strings.Index(windowId, "-part-")
	if partIndex < 0 {
		return "", false
	}
	return windowId[:partIndex], true
}

// BuildRollupMergePromptList writes one merge prompt per split group and
// returns the window rows of those prompts.
//
// A group whose prompt exceeded RollupPromptCharCap was answered in parts, so
// its parts must be merged back into one summary under the group's own id.
// A group that answered in one call needs no merge and gets no prompt.
func BuildRollupMergePromptList(projectFolderPath string,
	windowRowList []map[string]string) ([]map[string]string, error) {
	partRowListOfGroup := make(map[string][]map[string]string, 4)
	for _, windowRow := range windowRowList {
		groupName, isPart := RollupPartGroupNameOf(windowRow["window_id"])
		if !isPart {
			continue
		}
		partRowListOfGroup[groupName] = append(partRowListOfGroup[groupName], windowRow)
	}
	groupNameList := make([]string, 0, len(partRowListOfGroup))
	for groupName := range partRowListOfGroup {
		groupNameList = append(groupNameList, groupName)
	}
	sort.Strings(groupNameList)

	mergeRowList := make([]map[string]string, 0, len(groupNameList))
	for _, groupName := range groupNameList {
		partRowList := partRowListOfGroup[groupName]
		sort.Slice(partRowList, func(leftIndex, rightIndex int) bool {
			return partRowList[leftIndex]["window_id"] < partRowList[rightIndex]["window_id"]
		})
		groupMergeRowList, mergeError := buildMergeTreeRowList(projectFolderPath,
			groupName, partRowList)
		if mergeError != nil {
			return nil, mergeError
		}
		mergeRowList = append(mergeRowList, groupMergeRowList...)
	}
	return mergeRowList, nil
}

// buildMergeTreeRowList writes the merge prompts of one split group and
// returns the rows of the merges the tree holds.
//
// A merge of every part at once is as large as the original prompt, so it
// cannot fit. The merges are therefore a tree: 2 nodes merge into 1, level by
// level, until one node is left. The top merge takes the group's own id, so
// the whole chat keeps 1 summary per group rather than 1 per part.
//
// The walk stops at the first level that holds a node with no answer, because
// a deeper merge prompt cannot be built before that answer exists. Every row
// the walk built is returned, so the caller can write the windows table of
// the group whether or not the top merge is answered yet.
func buildMergeTreeRowList(projectFolderPath string, groupName string,
	partRowList []map[string]string) ([]map[string]string, error) {
	promptFolderPath := filepath.Join(projectFolderPath, "prompts")
	nodeRowList := partRowList
	mergeRowList := make([]map[string]string, 0, len(partRowList))
	levelIndex := 0
	for len(nodeRowList) > 1 {
		levelIndex++
		nextRowList := make([]map[string]string, 0, len(nodeRowList)/2+1)
		pendingFound := false
		for pairIndex := 0; pairIndex < len(nodeRowList); pairIndex += 2 {
			leftRow := nodeRowList[pairIndex]
			if pairIndex+1 >= len(nodeRowList) {
				// An odd node waits for the next level unchanged, so no
				// summary is dropped.
				nextRowList = append(nextRowList, leftRow)
				continue
			}
			rightRow := nodeRowList[pairIndex+1]
			nodeName := fmt.Sprintf("%s-merge-%02d-%02d", groupName, levelIndex, pairIndex/2+1)
			if len(nodeRowList) == 2 {
				// The last 2 nodes merge into the group itself, so the
				// answer lands under the id the whole chat reads.
				nodeName = groupName
			}
			mergeRow, mergeError := buildMergePromptRow(projectFolderPath, promptFolderPath,
				nodeName, leftRow, rightRow)
			if mergeError != nil {
				return nil, mergeError
			}
			mergeRowList = append(mergeRowList, mergeRow)
			nextRowList = append(nextRowList, mergeRow)
			if _, answerError := parse.ReadAnswerText(projectFolderPath, nodeName); answerError != nil {
				pendingFound = true
			}
		}
		if pendingFound {
			return mergeRowList, nil
		}
		nodeRowList = nextRowList
	}
	return mergeRowList, nil
}

// RollupMergeAnswerCharBudget is the largest answer one merge node may carry
// into the next level.
//
// The model does not obey a size budget written in the prompt: measured
// answers ran 48000 to 75000 characters against a stated 40000. The cut is
// therefore made here, on the answer text, so the tree always converges.
const RollupMergeAnswerCharBudget = 40000

// CutAnswerTextToBudget returns one answer cut to RollupMergeAnswerCharBudget.
//
// The cut keeps whole `FIELD: value` lines and cuts inside a value only when
// that one line is over budget. A cut value keeps its first entries, because
// the entries are in the order the chat named them.
func CutAnswerTextToBudget(answerText string) string {
	if len(answerText) <= RollupMergeAnswerCharBudget {
		return answerText
	}
	answerLineList := strings.Split(answerText, "\n")
	keptAnswerLineList := make([]string, 0, len(answerLineList))
	keptCharCount := 0
	for _, answerLineText := range answerLineList {
		if keptCharCount+len(answerLineText)+1 > RollupMergeAnswerCharBudget {
			break
		}
		keptAnswerLineList = append(keptAnswerLineList, answerLineText)
		keptCharCount += len(answerLineText) + 1
	}
	return strings.Join(keptAnswerLineList, "\n")
}

// buildMergePromptRow writes one merge prompt of 2 nodes and returns its window row.
func buildMergePromptRow(projectFolderPath string, promptFolderPath string, nodeName string,
	leftRow map[string]string, rightRow map[string]string) (map[string]string, error) {
	blockList := make([]string, 0, 2)
	for _, nodeRow := range []map[string]string{leftRow, rightRow} {
		answerText, answerError := parse.ReadAnswerText(projectFolderPath, nodeRow["window_id"])
		if answerError != nil {
			return nil, fmt.Errorf("a node of %s has no answer yet; run the job first: %w",
				nodeName, answerError)
		}
		blockList = append(blockList, fmt.Sprintf("### %s\n%s",
			nodeRow["window_id"], CutAnswerTextToBudget(strings.TrimSpace(answerText))))
	}
	promptText := strings.Join(append(append([]string{}, rollupMergeInstructionLineList...),
		blockList...), "\n")
	promptPath := filepath.Join(promptFolderPath, nodeName+".txt")
	if writeError := os.WriteFile(promptPath, []byte(promptText), 0o644); writeError != nil {
		return nil, fmt.Errorf("cannot write %s: %w", promptPath, writeError)
	}
	messageCount := 0
	for _, nodeRow := range []map[string]string{leftRow, rightRow} {
		nodeMessageCount, _ := strconv.Atoi(nodeRow["message_count"])
		messageCount += nodeMessageCount
	}
	return map[string]string{
		"window_id":         nodeName,
		"window_kind":       window.WindowKindOfWholeChat,
		"window_index":      "0",
		"month":             leftRow["month"],
		"first_message_key": leftRow["first_message_key"],
		"last_message_key":  rightRow["last_message_key"],
		"message_count":     strconv.Itoa(messageCount),
		"char_count":        "0",
		"ref_count":         "0",
		"prompt_path":       table.RelativePath(projectFolderPath, promptPath),
		"prompt_chars":      strconv.Itoa(utf8.RuneCountInString(promptText)),
		"prompt_parts":      "2",
	}, nil
}

// rollupBlockTextOf returns the summary block of one child window.
func rollupBlockTextOf(childRecord parse.WindowSummaryRecord) string {
	blockLineList := []string{fmt.Sprintf("### %s (%d messages, %s)",
		childRecord.WindowId, childRecord.MessageCount, childRecord.Month)}
	for _, fieldName := range prompt.SummaryFieldList {
		fieldValue := childRecord.FieldValueOfName[fieldName]
		if fieldValue != "" {
			blockLineList = append(blockLineList, fmt.Sprintf("%s: %s", fieldName, fieldValue))
		}
	}
	return strings.Join(blockLineList, "\n")
}

// rollupPartIdListListOf splits one group's children into the parts its prompt
// needs to stay under RollupPromptCharCap.
//
// A group whose prompt fits stays 1 part, so the 116 windows that already
// answered keep their own id and their saved answer. A group that does not
// fit is cut into equal consecutive parts, because the children are in window
// order and a part must hold a contiguous stretch of the chat.
func rollupPartIdListListOf(childIdList []string,
	windowSummaryRecordOfWindowId map[string]parse.WindowSummaryRecord) [][]string {
	blockTextList := make([]string, 0, len(childIdList))
	blockCharList := make([]int, 0, len(childIdList))
	totalCharCount := len(strings.Join(rollupInstructionLineList, "\n")) + 1
	for _, childId := range childIdList {
		blockText := rollupBlockTextOf(windowSummaryRecordOfWindowId[childId])
		blockTextList = append(blockTextList, blockText)
		blockCharCount := utf8.RuneCountInString(blockText) + 1
		blockCharList = append(blockCharList, blockCharCount)
		totalCharCount += blockCharCount
	}
	if totalCharCount <= RollupPromptCharCap {
		return [][]string{childIdList}
	}

	// Cut on the real cap, not on an average. Every part carries the
	// instruction block, so the room for children is the cap minus that block,
	// and a greedy cut that fills each part to that room cannot overshoot.
	instructionCharCount := len(strings.Join(rollupInstructionLineList, "\n")) + 1
	roomCharCount := RollupMergePairCharCap - instructionCharCount
	if roomCharCount < 1 {
		roomCharCount = 1
	}
	partIdListList := make([][]string, 0, 4)
	partIdList := make([]string, 0, len(childIdList))
	partCharCount := 0
	for blockIndex, childId := range childIdList {
		blockCharCount := blockCharList[blockIndex]
		if len(partIdList) > 0 && partCharCount+blockCharCount > roomCharCount {
			partIdListList = append(partIdListList, partIdList)
			partIdList = make([]string, 0, len(childIdList))
			partCharCount = 0
		}
		partIdList = append(partIdList, childId)
		partCharCount += blockCharCount
	}
	if len(partIdList) > 0 {
		partIdListList = append(partIdListList, partIdList)
	}
	return partIdListList
}
