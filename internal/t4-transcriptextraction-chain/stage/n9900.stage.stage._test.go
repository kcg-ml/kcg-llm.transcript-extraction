package stage

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t3-transcriptextraction-job/store"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t4-transcriptextraction-chain/chainunit"
)

// fakePiScript answers every call with 1 canned summary and records the call.
const fakePiScript = `#!/bin/sh
printf 'call\n' >> "$PI_CALL_LOG"
cat > /dev/null
cat <<'ANSWER'
TOPICS: one test window
PAPERS: none
TALKS: none
CODE: none
METHODS: none
MODELS: none
EXPERIMENTS: none
RESULTS: none
REASONS: none
CAUSAL: none
CLAIMS: none
OPEN: none
SUGGESTIONS: none
QUOTES: none
ANSWER
`

// testWindowColumnNameList is the column list of data/windows.csv.
var testWindowColumnNameList = []string{"window_id", "window_kind", "window_index",
	"month", "first_message_key", "last_message_key", "message_count", "char_count",
	"ref_count", "prompt_path", "prompt_chars", "prompt_parts"}

// windowRowOf returns 1 row of data/windows.csv for a 100-message window.
func windowRowOf(windowId string) map[string]string {
	return map[string]string{
		"window_id":         windowId,
		"window_kind":       chainunit.JobNameSummaryWindowOf100Messages,
		"window_index":      "0",
		"month":             "2026-02",
		"first_message_key": "000001-260201",
		"last_message_key":  "000010-260201",
		"message_count":     "10",
		"char_count":        "100",
		"ref_count":         "0",
		"prompt_path":       "prompts/" + windowId + ".txt",
		"prompt_chars":      "20",
		"prompt_parts":      "1",
	}
}

// appendWindowRow writes 1 window row and its prompt, the way a rule stage
// writes the next pass of a split tree.
func appendWindowRow(t *testing.T, projectFolderPath string, windowId string) {
	t.Helper()
	windowTablePath := filepath.Join(projectFolderPath, "data", "windows.csv")
	windowTable, readError := table.ReadTableIfPresent(windowTablePath,
		testWindowColumnNameList)
	if readError != nil {
		t.Fatalf("cannot read %s: %v", windowTablePath, readError)
	}
	windowTable.AppendRow(windowRowOf(windowId))
	if writeError := windowTable.WriteTable(windowTablePath); writeError != nil {
		t.Fatalf("cannot write %s: %v", windowTablePath, writeError)
	}
	promptFolderPath := filepath.Join(projectFolderPath, "prompts")
	if createError := os.MkdirAll(promptFolderPath, 0o755); createError != nil {
		t.Fatalf("cannot create %s: %v", promptFolderPath, createError)
	}
	promptPath := filepath.Join(promptFolderPath, windowId+".txt")
	if writeError := os.WriteFile(promptPath, []byte("prompt of "+windowId), 0o644); writeError != nil {
		t.Fatalf("cannot write %s: %v", promptPath, writeError)
	}
}

// TestRunJobStageConvergesAndResumes proves the 3 rules of
// design.transcriptextraction-durable-execution.txt with a fake model: the
// job answers 2 units, a later pass adds 1 unit, the job answers it, and a
// second run makes no call at all.
func TestRunJobStageConvergesAndResumes(t *testing.T) {
	projectFolderPath := t.TempDir()
	callLogPath := filepath.Join(projectFolderPath, "call-log.txt")
	piScriptPath := filepath.Join(projectFolderPath, "fake-pi.sh")
	if writeError := os.WriteFile(piScriptPath, []byte(fakePiScript), 0o755); writeError != nil {
		t.Fatalf("cannot write the fake pi: %v", writeError)
	}
	t.Setenv("PI_BIN", piScriptPath)
	t.Setenv("PI_CALL_LOG", callLogPath)

	windowTablePath := filepath.Join(projectFolderPath, "data", "windows.csv")
	windowTable := table.NewTable(testWindowColumnNameList)
	if writeError := windowTable.WriteTable(windowTablePath); writeError != nil {
		t.Fatalf("cannot write %s: %v", windowTablePath, writeError)
	}
	appendWindowRow(t, projectFolderPath, "summary-window-of-100-messages-000001")
	appendWindowRow(t, projectFolderPath, "summary-window-of-100-messages-000002")

	jobName := chainunit.JobNameSummaryWindowOf100Messages
	jobSettings := store.JobSettings{JobName: jobName, WorkerCount: 2, PollSeconds: 1,
		ModelName: "fake-model", ProviderName: "fake.provider", TimeoutSeconds: 60, RetryCount: 0,
		RetrySleepSeconds: 0, StallSeconds: 30}
	chainSettings := ChainSettings{ProjectFolderPath: projectFolderPath,
		JobSettings: jobSettings, RunModelStages: true}

	passCount := 0
	nextPassFunction := func() error {
		passCount++
		if passCount == 2 {
			appendWindowRow(t, projectFolderPath, "summary-window-of-100-messages-000003")
		}
		return nil
	}

	if runError := RunJobStage(chainSettings, jobName, nextPassFunction); runError != nil {
		t.Fatalf("the job did not converge: %v", runError)
	}
	if callCount := countLine(t, callLogPath); callCount != 3 {
		t.Fatalf("the first run made %d calls, want 3", callCount)
	}
	if doneCount := countDoneFile(t, projectFolderPath, jobName); doneCount != 3 {
		t.Fatalf("the first run wrote %d answers, want 3", doneCount)
	}

	if runError := RunJobStage(chainSettings, jobName, func() error { return nil }); runError != nil {
		t.Fatalf("the second run did not converge: %v", runError)
	}
	if callCount := countLine(t, callLogPath); callCount != 3 {
		t.Fatalf("the resumed run made %d calls, want 0 new calls and 3 in all", callCount)
	}
}

// countLine returns the number of lines of 1 file, and 0 when it is absent.
func countLine(t *testing.T, filePath string) int {
	t.Helper()
	fileBytes, readError := os.ReadFile(filePath)
	if readError != nil {
		return 0
	}
	return len(strings.Fields(string(fileBytes)))
}

// countDoneFile returns the number of answer files of 1 job.
func countDoneFile(t *testing.T, projectFolderPath string, jobName string) int {
	t.Helper()
	doneFilePathList, globError := filepath.Glob(filepath.Join(projectFolderPath,
		"model-answer", "job", jobName, "done", "*.txt"))
	if globError != nil {
		t.Fatalf("cannot list the done files: %v", globError)
	}
	return len(doneFilePathList)
}
