package store

// JobSettings holds the options of one run.
type JobSettings struct {
	JobName      string
	WorkerCount  int
	PollSeconds  int
	ModelName    string
	ProviderName string

	// ThinkingLevel is the reasoning budget pi gives the model: off,
	// minimal, low, medium, high, xhigh, or max. An empty level keeps the
	// model's own default. A reasoning model spends output tokens on its
	// reasoning first, so a long answer can be truncated by a level that is
	// too high for the model's output limit.
	ThinkingLevel     string
	TimeoutSeconds    int
	RetryCount        int
	RetrySleepSeconds int
	UnitLimit         int
	PrintStatusOnly   bool
	RetryFailedOnly   bool

	// StallSeconds is how long a call may go without growing its output
	// before the runner kills it. A call that hangs holds its worker for the
	// whole timeout otherwise, so a stall is caught far sooner.
	StallSeconds int

	// ProbeOnly makes one call on the first pending unit and prints its
	// seconds, chars, and chars per second without saving an answer. It
	// checks a provider before a long run.
	ProbeOnly bool
}
