package lock

// jobRunLockRecord is the text of the lock file: the pid, then the start time.
type jobRunLockRecord struct {
	Pid       int
	StartedAt string
}
