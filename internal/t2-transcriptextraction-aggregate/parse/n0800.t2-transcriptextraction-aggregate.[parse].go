package parse

// WindowSummaryRecord is one parsed window summary.
type WindowSummaryRecord struct {
	WindowId         string
	WindowKind       string
	Month            string
	FirstMessageKey  string
	LastMessageKey   string
	MessageCount     int
	AnswerCharCount  int
	FieldValueOfName map[string]string
}
