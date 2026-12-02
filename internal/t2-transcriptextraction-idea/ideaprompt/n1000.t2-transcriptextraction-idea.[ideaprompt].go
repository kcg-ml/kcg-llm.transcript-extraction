package ideaprompt

// WindowKindOf10Messages is the window kind phase 1 reads.
//
// The value is the one the summary group states, and this project repeats it
// because a project imports only a lower tier. The test in
// n9900.ideaprompt._test.go fails when the 2 values disagree.
const WindowKindOf10Messages = "summary-window-of-10-messages"

// IdeaWindowTableColumnNames are the columns of data/idea_windows.csv.
//
// The table holds one row per 10-message window, with the prompt path the job
// reads and the message keys that bound the window, so a reader can find the
// chat text behind any extracted entry.
var IdeaWindowTableColumnNames = []string{"idea_window_id", "window_kind",
	"month", "first_message_key", "last_message_key", "message_count",
	"prompt_path", "prompt_chars"}

// SummaryFieldColumn is one field of a summary answer and the column of
// `data/summaries.csv` that holds it.
type SummaryFieldColumn struct {
	// FieldName is the field name the summary prompt asked for, e.g.
	// `PAPERS`.
	FieldName string

	// ColumnName is the column of `data/summaries.csv` that holds it, e.g.
	// `papers`.
	ColumnName string
}

// SummaryFieldColumnList maps every field of a summary answer to its column,
// in the order the summary prompt asks for them.
//
// The summary table holds all 14 fields, so this stage reads the 5 it needs
// from the same row and the other 9 stay available to a later phase.
var SummaryFieldColumnList = []SummaryFieldColumn{
	{FieldName: "TOPICS", ColumnName: "topics"},
	{FieldName: "PAPERS", ColumnName: "papers"},
	{FieldName: "TALKS", ColumnName: "talks"},
	{FieldName: "CODE", ColumnName: "code"},
	{FieldName: "METHODS", ColumnName: "methods"},
	{FieldName: "MODELS", ColumnName: "models"},
	{FieldName: "EXPERIMENTS", ColumnName: "experiments"},
	{FieldName: "RESULTS", ColumnName: "results"},
	{FieldName: "REASONS", ColumnName: "reasons"},
	{FieldName: "CAUSAL", ColumnName: "causal"},
	{FieldName: "CLAIMS", ColumnName: "claims"},
	{FieldName: "OPEN", ColumnName: "open"},
	{FieldName: "SUGGESTIONS", ColumnName: "suggestions"},
	{FieldName: "QUOTES", ColumnName: "quotes"},
}
