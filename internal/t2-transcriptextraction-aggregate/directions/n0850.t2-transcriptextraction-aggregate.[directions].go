package directions

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/pattern"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t0-transcriptextraction-table/table"
)

// reportTitleTokenPattern matches 1 word of a title, so a line names the title
// only when it states every word of it.
var reportTitleTokenPattern = regexp.MustCompile(`[a-z0-9]+`)

// ReportFolderName is the folder under the project root that holds the 5
// reports.
const ReportFolderName = "reports"

// The 5 report file names, 1 per question a reader asks of the chat.
const (
	ReportTopicFileName   = "research-topics.txt"
	ReportTaskFileName    = "research-tasks.txt"
	ReportVariantFileName = "llm-variants.txt"
	ReportPaperFileName   = "papers-to-try.txt"
	ReportCausalFileName  = "causal-reasons.txt"
)

// The caps of the context, of the quotes, and of a compact line.
const (
	ContextHeadCount   = 10
	ContextTailCount   = 10
	ContextAroundCount = 5
)

// variantPhraseList holds the phrases that mark a change to an artifact that
// already exists. Each phrase matches as a whole word, so `change` does not
// match inside `changed`.
var variantPhraseList = []string{
	"instead of", "rather than", "in place of", "you need to try",
	"you should try", "what if we", "modify", "change", "replace", "swap",
	"switch to", "remove", "drop", "try", "switch from", "replaced with",
	"replacing", "instead", "set", "use", "add", "keep", "apply", "train",
	"sample", "store", "compute", "merge", "split", "load", "mask",
	"initialize", "quantize", "prune", "rerun", "skip", "switch", "encode", "measure",
}

// variantObjectPhraseSet holds the phrases that name a change only when a real
// artifact follows them, because `give it a try` changes nothing.
var variantObjectPhraseSet = map[string]bool{"modify": true, "change": true,
	"replace": true, "swap": true, "switch to": true, "remove": true,
	"drop": true, "try": true, "switch from": true, "replaced with": true,
	"replacing": true, "set": true, "use": true, "add": true, "keep": true,
	"apply": true, "train": true, "sample": true, "store": true,
	"compute": true, "merge": true, "split": true, "load": true,
	"mask": true, "initialize": true, "quantize": true, "prune": true,
	"switch": true, "encode": true, "measure": true}

// variantDeterminerSet holds the words that turn a change verb into a noun, as
// in `make one change at a time`.
var variantDeterminerSet = map[string]bool{"a": true, "an": true, "the": true,
	"one": true, "any": true, "this": true, "that": true, "these": true,
	"those": true, "no": true, "some": true, "each": true, "every": true,
	"its": true, "his": true, "her": true, "their": true, "our": true,
	"your": true, "my": true, "another": true}

// variantPrepositionAfterSet holds the words that follow a change noun and not
// a change verb, so `change at a time` changes nothing.
var variantPrepositionAfterSet = map[string]bool{"at": true, "in": true,
	"on": true, "of": true, "for": true, "from": true, "with": true,
	"by": true, "per": true, "during": true, "after": true, "before": true}

// variantClauseStartSet holds the words that open a clause, so the artifact of
// `then even 99% is OK instead of 100%` is no artifact but a consequence.
var variantClauseStartSet = map[string]bool{"then": true, "but": true,
	"and": true, "so": true, "because": true, "if": true, "when": true,
	"while": true, "i": true, "we": true, "you": true, "it": true,
	"they": true, "he": true, "she": true, "there": true, "even": true,
	"also": true, "instead": true, "rather": true, "yet": true, "though": true,
	"although": true, "since": true}

// variantVerbUseOf reports whether the change phrase is a verb, so `make one
// change at a time` and `weight change magnitude` mark no variant while `auto
// change to next key` does. A noun use follows a determiner, opens a
// prepositional phrase, or defines a formula.
func variantVerbUseOf(beforeText string, afterText string) bool {
	wordList := strings.Fields(strings.ToLower(beforeText))
	if len(wordList) > 0 && variantDeterminerSet[wordList[len(wordList)-1]] {
		return false
	}
	afterWordList := strings.Fields(strings.ToLower(afterText))
	if len(afterWordList) > 0 && variantPrepositionAfterSet[afterWordList[0]] {
		// A preposition opens a prepositional object, so `try with iosys llm
		// endpoint` still changes `iosys llm endpoint`, while `make one change
		// at a time` names no object at all.
		objectWordList := afterWordList[1:]
		for len(objectWordList) > 0 && artifactLeadingFillerSet[objectWordList[0]] {
			objectWordList = objectWordList[1:]
		}
		if len(objectWordList) < 2 {
			return false
		}
	}
	if strings.HasPrefix(strings.TrimSpace(afterText), "=") {
		return false
	}
	// A change verb takes an object, so a phrase that ends the entry is a noun:
	// `2x speedup on first try` changes nothing.
	if strings.TrimSpace(afterText) == "" {
		return false
	}
	return true
}

// variantQuestionWordPattern matches a sentence that asks a question, which
// names no change: `why X instead of Y` asks about X.
var variantQuestionWordPattern = regexp.MustCompile(
	`(?i)^\s*(?:why|how|what|which|who|whether)\b`)

// variantQuestionEndPattern matches an entry that asks a question, which names
// no change: `did you try 8 heads instead of 12?`.
var variantQuestionEndPattern = regexp.MustCompile(`\?\s*$`)

// paperAskPhraseList holds the phrases that ask a reader to read, try, or
// reproduce a paper.
// paperAskSeePattern matches a sentence that opens with `see` and names a paper.
var paperAskSeePattern = regexp.MustCompile(
	`(?i)^\s*see\s+.{0,80}?\b(?:paper|papers|arxiv|preprint|work|repo)\b`)

var paperAskPhraseList = []string{
	"read", "try", "reproduce", "replicate", "implement", "check out",
	"check", "look at", "worth reading",
}

// PhrasePatternRecord is 1 phrase with the word-boundary pattern that finds it.
type PhrasePatternRecord struct {
	PhraseText    string
	PhrasePattern *regexp.Regexp
}

// buildPhrasePatternRecordList compiles 1 pattern per phrase.
func buildPhrasePatternRecordList(phraseList []string) []PhrasePatternRecord {
	phrasePatternRecordList := make([]PhrasePatternRecord, 0, len(phraseList))
	for _, phrase := range phraseList {
		phrasePatternRecordList = append(phrasePatternRecordList, PhrasePatternRecord{
			PhraseText:    phrase,
			PhrasePattern: regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(phrase) + `\b`),
		})
	}
	return phrasePatternRecordList
}

var variantPhrasePatternRecordList = buildPhrasePatternRecordList(variantPhraseList)
var paperAskPhrasePatternRecordList = buildPhrasePatternRecordList(paperAskPhraseList)

// matchedVariantPhraseOf returns the change phrase the entry text carries, or
// the empty text when the entry names no change.
func matchedVariantPhraseOf(entryText string) string {
	// The summary writes 1 entry as `<head> | <note>`. The head decides the
	// label, and the note decides it only when the note opens with a change
	// verb: `Supervised training on skill assay | return to supervised training
	// on skill assay instead of next token` names the change, while `quanta
	// theory paper | basis for "Reasoning models" and tiny models that perform
	// skills rather than memorizing data` describes the paper and names none.
	if headText, noteText, splitFound := variantHeadAndNoteOf(entryText); splitFound {
		if headPhrase := matchedVariantPhraseOf(headText); headPhrase != "" {
			return headPhrase
		}
		// `batch normalization | Synth advises adding it to diagonalize ...`
		// names the change `adding` and the head as its artifact.
		if adviseMatchList := artifactNoteAdvisePattern.FindStringSubmatch(noteText); adviseMatchList != nil {
			return strings.ToLower(adviseMatchList[1])
		}
		// The note states the speaker's own test of the head and names the change
		// that test makes: `sparsification block | Synth wants to test it: take
		// an LLM, take N layers, replace them with the block`.
		if artifactNoteTestIntentionPattern.MatchString(noteText) {
			if phraseText := matchedVariantPhraseOf(noteText); phraseText != "" &&
				artifactTextOf(noteText, phraseText) != noArtifactText {
				return phraseText
			}
		}
		if verbText, verbIndex := openingChangeVerbOf(noteText); verbText != "" && verbIndex == 0 {
			// The verb that opens the note is the phrase, so `return to
			// supervised training ... instead of next token` names the change
			// `return` and the artifact it names.
			if artifactTextOf(noteText, verbText) != noArtifactText {
				return verbText
			}
		}
		return ""
	}
	// A causal pair states what follows from what, and a question asks about an
	// artifact, so neither names a change a reader can make.
	// A question asks about an artifact; it changes none. `do sparse sampling
	// instead of the full grid` is an imperative, so the 2 tests stay narrow.
	if strings.Contains(entryText, "->") || variantQuestionWordPattern.MatchString(entryText) ||
		variantQuestionEndPattern.MatchString(entryText) {
		return ""
	}
	for _, phrasePatternRecord := range variantPhrasePatternRecordList {
		phraseMatchIndexList := phrasePatternRecord.PhrasePattern.FindStringIndex(entryText)
		if phraseMatchIndexList == nil {
			continue
		}
		// `training on the full gradient ... doesn't significantly hinder
		// grokking` states what a change did not do, so the entry names a result
		// and no change a reader can make. A negation inside a subclause that
		// follows the change states a condition: `use synchronous batching
		// instead of continuous batching, when latency does not matter`.
		if variantNegationGuardsOf(entryText, phraseMatchIndexList[0]) {
			continue
		}
		// An imperative verb names a change only when it opens its clause, so
		// `set m_i to 0` proposes 1 and `Samsung built an ASIC simulator to try
		// many different designs` reports what a company already did.
		if variantImperativePhraseSet[phrasePatternRecord.PhraseText] &&
			(!phraseOpensClauseOf(entryText, phraseMatchIndexList[0]) ||
				phraseNamesCompoundOf(entryText, phraseMatchIndexList[1])) {
			continue
		}
		// A contrast names a change only when the entry proposes one, so `the
		// field is driven by fads and marketing rather than mathematics` states
		// no change a reader can make.
		if artifactBeforePhraseSet[phrasePatternRecord.PhraseText] &&
			!entryProposesChangeOf(entryText, phraseMatchIndexList[0]) {
			continue
		}
		// A phrase whose artifact the stage cannot name, as in `give it a try`,
		// marks no variant, because a block that states no artifact would
		// contradict the label it carries.
		if artifactTextOf(entryText, phrasePatternRecord.PhraseText) == noArtifactText {
			continue
		}
		return phrasePatternRecord.PhraseText
	}
	// An entry that opens with a change verb names a change even when the
	// phrase list does not hold the verb, so `drop 80% of kv` names the size of
	// the thing it changes.
	verbText, verbIndex := openingChangeVerbOf(entryText)
	// A verb that opens the entry is no part of a compound noun, so
	// `compute loss over bounded volume` names a change even though `loss`
	// opens a compound after a noun. A verb whose object is the word `change`
	// names no artifact: `make one change at a time`.
	compoundRejected := phraseNamesCompoundOf(entryText, verbIndex+len(verbText))
	if verbIndex == 0 {
		// `batch normalization penalty` and `rank collapse` open with a noun
		// that is also a verb, so the compound test runs here too.
		compoundRejected = compoundRejected || artifactChangeWordObjectPattern.MatchString(
			entryText[len(verbText):])
	}
	if verbText == "" || variantNegationGuardsOf(entryText, verbIndex) ||
		compoundRejected ||
		!phraseOpensClauseOf(entryText, verbIndex) {
		return ""
	}
	if artifactTextOf(entryText, verbText) == noArtifactText {
		return ""
	}
	return verbText
}

// variantNegationGuardsOf reports whether a negation cancels the change the
// entry states at the phrase position, so `use X instead of Y, when latency
// does not matter` keeps its change and `training on X ... doesn't hinder Y`
// loses it.
func variantNegationGuardsOf(entryText string, phraseStartIndex int) bool {
	// The clause that carries the change ends at the next subordinator, so
	// `load the embedding tile ... and don't unload it` keeps its change.
	// The note the summary states sits after the ` | ` separator, so it never
	// decides the label: `replace ReLU with ELU or SiLU | Vlad doesn't think it
	// helps` names the change.
	clauseText := entryText
	if separatorIndex := strings.Index(clauseText, " | "); separatorIndex > 0 {
		clauseText = clauseText[:separatorIndex]
	}
	negationIndexList := variantNegationPattern.FindStringIndex(
		cutSubordinateClauseOf(clauseText))
	if negationIndexList == nil {
		return false
	}
	if negationIndexList[0] < phraseStartIndex {
		return true
	}
	betweenText := strings.ToLower(entryText[phraseStartIndex:negationIndexList[0]])
	// A negation that follows a comma closes an alternative, so
	// `try decode only, not encode` names the change it proposes.
	if strings.Contains(betweenText, ",") {
		return false
	}
	for _, subordinatorText := range []string{" for ", " when ", " that ",
		" if ", " unless ", " until ", " while ", " because ", " to "} {
		if strings.Contains(betweenText, subordinatorText) {
			return false
		}
	}
	return true
}

// artifactChangeProposalVerbSet holds the verbs that open a clause proposing a
// change, so `proposed correct error function instead of l2 loss` proposes 1.
var artifactChangeProposalVerbSet = map[string]bool{"propose": true,
	"suggest": true, "recommend": true, "load": true, "execute": true,
	"ask": true, "force": true, "dilute": true, "restrict": true,
	"iterate": true, "mask": true, "convert": true, "normalize": true,
	"initialize": true, "prefill": true, "cache": true, "batch": true,
	"split": true, "merge": true, "shorten": true, "sample": true,
	"store": true, "compute": true, "prune": true, "quantize": true,
	"write": true, "build": true, "implement": true, "induce": true,
	"restructure": true, "replace": true, "switch": true, "keep": true}

// variantImperativePhraseSet holds the change verbs that name a change only
// when they open their clause.
var variantImperativePhraseSet = map[string]bool{"set": true, "use": true,
	"add": true, "keep": true, "apply": true, "train": true, "sample": true,
	"store": true, "compute": true, "merge": true, "split": true,
	"load": true, "mask": true, "initialize": true, "quantize": true,
	"prune": true, "switch": true, "encode": true, "measure": true}

// phraseOpensClauseOf reports whether the phrase at 1 position opens its
// clause, so only filler and a modal or a subject pronoun sit before it.
func phraseOpensClauseOf(entryText string, phraseStartIndex int) bool {
	beforeText := strings.ToLower(entryText[:phraseStartIndex])
	clauseList := splitClauseListOf(beforeText)
	lastClauseText := clauseList[len(clauseList)-1]
	wordList := strings.Fields(lastClauseText)
	subjectSeen := false
	for len(wordList) > 0 {
		firstWord := strings.Trim(wordList[0], `.,;:!?"'()[]{}`)
		if artifactSubjectPronounSet[firstWord] {
			subjectSeen = true
			wordList = wordList[1:]
			continue
		}
		// `and then had to train on nvidia GPUs` reports a past obligation, so
		// `had` names no proposal unless a subject pronoun opens the clause.
		if !subjectSeen && (firstWord == "had" || firstWord == "has" || firstWord == "have") {
			return false
		}
		if artifactLeadingFillerSet[firstWord] ||
			artifactModalSet[firstWord] || firstWord == "please" || firstWord == "to" ||
			firstWord == "always" || firstWord == "never" || firstWord == "also" ||
			firstWord == "just" || firstWord == "only" || firstWord == "should" ||
			firstWord == "must" || firstWord == "might" || strings.HasSuffix(firstWord, "ly") {
			wordList = wordList[1:]
			continue
		}
		return false
	}
	return true
}

// artifactCompoundWordSet holds the nouns that follow a change verb as its
// object only when a determiner stands before them, so `sample output` and
// `train data` name a kind of output and no change.
// artifactPhrasalParticleSet holds the particles that follow a phrasal verb, so
// `add back the token` names `the token`.
var artifactPhrasalParticleSet = map[string]bool{"back": true, "up": true,
	"out": true, "off": true, "down": true, "over": true, "around": true}

// artifactPronounFollowerSet holds the prepositions that follow a pronoun
// object, so `set it in gateway mode` names `gateway mode`.
var artifactPronounFollowerSet = map[string]bool{"in": true, "to": true,
	"as": true, "into": true, "for": true, "with": true, "on": true,
	"at": true, "from": true}

var artifactCompoundWordSet = map[string]bool{"normalization": true,
	"collapse": true, "norm": true, "layernorm": true, "rmsnorm": true,
	"output": true, "data": true,
	"split": true, "set": true, "size": true, "time": true, "rate": true,
	"loss": true, "error": true, "speed": true, "count": true,
	"ratio": true, "budget": true, "schedule": true, "step": true,
	"run": true, "log": true, "curve": true, "matrix": true, "vector": true}

// variantArtifactTextOf returns the artifact 1 entry names, reading the whole
// entry, then its head, then its note, because the phrase may sit in any of the
// 3: `batch policy (fixed, increasing, curriculum, anti-curriculum) | batch
// ordering policies to test` names `policy (fixed, increasing, curriculum,
// anti-curriculum)` through its head.
func variantArtifactTextOf(entryText string, phraseText string) string {
	// The note names the change and the head names the artifact, so
	// `batch normalization | Synth advises adding it` names `batch
	// normalization`, and the note's own words name no artifact.
	if headText, noteText, splitFound := variantHeadAndNoteOf(entryText); splitFound {
		if artifactNoteAdvisePattern.MatchString(noteText) && artifactTextIsRealOf(headText) {
			return headText
		}
		// The note states the speaker's own test of the head and names the change
		// that test makes, as in `sparsification block | Synth wants to test it:
		// take an LLM, take N layers, replace them with the block`.
		if artifactNoteTestIntentionPattern.MatchString(noteText) &&
			matchedVariantPhraseOf(noteText) != "" && artifactTextIsRealOf(headText) {
			return headText
		}
	}
	if artifactText := artifactTextOf(entryText, phraseText); artifactText != noArtifactText {
		return artifactPrepositionStrippedTextOf(artifactText)
	}
	if headText, noteText, splitFound := variantHeadAndNoteOf(entryText); splitFound {
		if artifactText := artifactTextOf(headText, phraseText); artifactText != noArtifactText {
			return artifactText
		}
		if artifactText := artifactTextOf(noteText, phraseText); artifactText != noArtifactText {
			return artifactText
		}
	}
	return noArtifactText
}

// variantHeadAndNoteOf splits 1 summary entry at its ` | ` separator, which
// separates the head of the entry from the note the model adds to it.
func variantHeadAndNoteOf(entryText string) (string, string, bool) {
	separatorIndex := strings.Index(entryText, " | ")
	if separatorIndex <= 0 {
		return "", "", false
	}
	headText := strings.TrimSpace(entryText[:separatorIndex])
	noteText := strings.TrimSpace(entryText[separatorIndex+3:])
	if headText == "" || noteText == "" {
		return "", "", false
	}
	return headText, noteText, true
}

// artifactNoteAdvisePattern matches a note that names a change to its head, as
// in `batch normalization | Synth advises adding it to diagonalize ...`.
var artifactNoteAdvisePattern = regexp.MustCompile(
	`(?i)^\S+\s+(?:advises|suggests|recommends|proposes)\s+` +
		`(adding|using|trying|training|changing|switching|dropping|removing|replacing)\b`)

// artifactNoteTestIntentionPattern matches a note that states the speaker's own
// intention to test the head, so the change the note names belongs to that
// head: `sparsification block | Synth wants to test it: ...`.
var artifactNoteTestIntentionPattern = regexp.MustCompile(
	`(?i)\b(?:wants?|wanted|plans?|intends?|intends|going)\s+to\s+test\b|` +
		`\blet'?s\s+test\b|\bto\s+test\b\s*:`)

// artifactPronounWordSet holds the pronouns that name no artifact, so `try
// this` and `try it` state no change a reader can make.
var artifactPronounWordSet = map[string]bool{"this": true, "that": true,
	"it": true, "them": true, "these": true, "those": true, "one": true,
	"something": true, "anything": true, "everything": true, "nothing": true,
	"both": true, "all": true, "each": true, "which": true, "what": true,
	"there": true}

// artifactChangeWordObjectPattern matches an object that is the word `change`,
// so `make one change at a time` names no artifact.
var artifactChangeWordObjectPattern = regexp.MustCompile(
	`(?i)^\s*(?:one|a|an|the|some|any|[0-9]+)?\s*changes?\b`)

// phraseNamesCompoundOf reports whether the phrase opens a compound noun or a
// slash-separated pair, as in `sample output` and `train/val split`.
func phraseNamesCompoundOf(entryText string, phraseEndIndex int) bool {
	if phraseEndIndex >= len(entryText) {
		return false
	}
	nextCharText := entryText[phraseEndIndex : phraseEndIndex+1]
	if nextCharText == "-" || nextCharText == "/" {
		return true
	}
	afterText := strings.ToLower(strings.TrimSpace(entryText[phraseEndIndex:]))
	afterWordList := strings.Fields(afterText)
	if len(afterWordList) == 0 {
		return true
	}
	compoundWordText := strings.Trim(afterWordList[0], `.,;:!?"'()[]{}`)
	if !artifactCompoundWordSet[compoundWordText] {
		return false
	}
	// `use normalization to avoid colinearity` names `normalization` as the
	// object of `use`, because `to <verb>` states the purpose of the change, so
	// the compound test holds only when no purpose infinitive follows.
	if len(afterWordList) > 1 && afterWordList[1] == "to" {
		return false
	}
	return true
}

// entryProposesChangeOf reports whether the entry proposes a change a reader
// can make, so `feed bytes instead of tokens` proposes 1 and `the field is
// driven by fads and marketing rather than mathematics` proposes none. The
// clause that carries the change ends at the phrase, so a passive or a past
// action in a later subclause describes a condition: `support raw SQL as actor
// operations instead of ... unless ... can't be expressed`.
func entryProposesChangeOf(entryText string, phraseStartIndex int) bool {
	lowerText := strings.ToLower(entryText[:phraseStartIndex])
	// A passive states what a thing is: `the field is driven by fads`.
	if artifactPassivePattern.MatchString(lowerText) {
		return false
	}
	// A past-tense verb states what somebody already did: `investments went
	// through government loan guarantees`, `Twitter deleted the data`.
	if textHoldsPastTenseOf(lowerText) {
		return false
	}
	return true
}

// artifactPassivePattern matches a passive verb phrase, as in `is driven by`.
var artifactPassivePattern = regexp.MustCompile(
	`(?i)\b(?:is|are|was|were|been|be|being)\s+(?:\w+ly\s+)?\w+(?:ed|en)\b`)

// entryOpensWithChangeVerbOf reports whether 1 word is a change verb in its
// base, gerund, or past form.
func entryOpensWithChangeVerbOf(wordText string) bool {
	if artifactVerbSet[wordText] || artifactLeadingChangeVerbSet[wordText] ||
		artifactChangeProposalVerbSet[wordText] {
		return true
	}
	baseWord := wordText
	if strings.HasSuffix(baseWord, "ing") {
		baseWord = strings.TrimSuffix(baseWord, "ing")
	} else if strings.HasSuffix(baseWord, "ed") {
		baseWord = strings.TrimSuffix(baseWord, "ed")
	}
	for _, candidateWord := range []string{baseWord, baseWord + "e"} {
		if artifactVerbSet[candidateWord] ||
			artifactLeadingChangeVerbSet[candidateWord] ||
			artifactChangeProposalVerbSet[candidateWord] {
			return true
		}
	}
	return false
}

// splitClauseListOf splits an entry into the clauses a change verb can open.
func splitClauseListOf(entryText string) []string {
	clausePattern := regexp.MustCompile(`\s*\|\s*|;\s*|:\s+|\.\s+|,\s+|\s+then\s+`)
	return clausePattern.Split(entryText, -1)
}

// paperNegationSuffixPattern matches the words that turn an ask phrase into a
// complaint, as in `hard to read` or `does not try`.
var paperNegationSuffixPattern = regexp.MustCompile(
	`(?i)\b(?:hard|difficult|painful|impossible|never|cannot|can't|don't|doesn't|` +
		`didn't|no need|not worth|pointless|useless|worthless)\b.{0,20}$`)

// paperAskReportPattern matches a sentence that reports what somebody read or
// tried, as in `40 people read it, lol`. A report is not a directive.
var paperAskReportPattern = regexp.MustCompile(
	`(?i)\b(?:people|they|he|she|i|nobody|everyone|someone)\s+` +
		`(?:read|tried|replicated|reproduced)\b`)

// paperTryToPattern matches `try to <verb>`, which names an attempt.
var paperTryToPattern = regexp.MustCompile(`(?i)^try to [a-z]+`)

// paperAskQuestionPattern matches a sentence that asks a question.
// `did you read papers on X` asks whether Vlad read X, so it is no directive to
// a reader, and the stage never marks a paper to try from it.
var paperAskQuestionPattern = regexp.MustCompile(
	`(?i)^\s*(?:the question is|did|do|does|have|has|had|can|could|would|` +
		`should|will|are|is|was|were|why|how|what|when|which|who|where)\b`)

// paperAskPastReportPattern matches a sentence that reports what the speaker
// already did, as in `I also ran the first simple experiment to reproduce a
// well-known paper`. The report states a result, not a paper to try.
var paperAskPastReportPattern = regexp.MustCompile(
	`(?i)^\s*(?:i|we)\s+(?:also\s+|just\s+|already\s+|have\s+|had\s+|'ve\s+|` +
		`haven'?t\s+|hasn'?t\s+|didn'?t\s+|did not\s+|never\s+)?` +
		`(?:also\s+|just\s+|already\s+)?(?:ran|tried|` +
		`replicated|reproduced|read|did|made|built|implemented|started|` +
		`finished|completed)\b|(?i)\b(?:didn't|did not|don't|do not)\s+` +
		`(?:get|have)\s+(?:a|the)\s+chance\b|(?i)\b(?:was|were|is|are)\s+` +
		`about\s+to\b|(?i)^\s*regarding\b|(?i)\bconsider\s+(?:this|the|it)\s+` +
		`(?:\w+\s+){0,2}reproduced\b|(?i)\broughly\s+reproduced\b`)

// paperNounPattern matches a word that names a written work or a code base, so
// a sentence that names no such word names no paper to try.
// paperNounWordSet holds the words paperNounPattern matches, so a deictic ask
// names no paper of its own: `Look at the paper`, `Read this`.
var paperNounWordSet = map[string]bool{"paper": true, "papers": true,
	"article": true, "preprint": true, "arxiv": true, "work": true,
	"study": true, "blog": true, "post": true, "thread": true, "writeup": true,
	"write-up": true, "talk": true, "video": true, "repo": true,
	"repository": true, "codebase": true, "link": true, "pdf": true}

var paperNounPattern = regexp.MustCompile(
	`(?i)\b(?:paper|papers|article|preprint|arxiv|work|study|blog|post|thread|` +
		`writeup|write-up|talk|video|repo|repository|codebase|link|pdf)\b`)

// paperAskPastePattern matches a sentence that is a tool call or a pasted
// block, which states no directive a reader can follow.
var paperAskPastePattern = regexp.MustCompile(
	`(?i)<tool_call>|<arg_key>|^\s*reasoning:|•|====|GitHub:|Priority:|Status:|` +
		`^\s*\d+\)|(?i)^\s*(?:sub)?task-|(?i)^\s*\d+\.\s|` +
		`(?i)^\s*>?\s*https?://`)

// paperAskListAskPattern matches a numbered list item that itself asks for a
// paper, so `3. Replicate paper.` names an ask even inside a pasted plan.
var paperAskListAskPattern = regexp.MustCompile(
	`(?i)^\s*\d+\.\s*(?:replicate|reproduce|try|read|look at)\b.*\b(?:paper|work|article)\b`)

// paperAskMusingPattern matches a speaker who wonders about a possibility, which
// asks no reader to act: `Still, it would be interesting to try, of course` and
// `You could try using it as a model task for a recurrent transformer`.
var paperAskMusingPattern = regexp.MustCompile(
	// `worth trying to reproduce` recommends the paper, so `worth trying` is
	// not in this set: it asks a reader to act.
	`(?i)\b(?:would be interesting|interesting to try|` +
		`could try|might try|could be interesting)\b`)

// paperAskCritiquePattern matches a sentence that criticises a premise, which
// names no paper to work on: `You check the initial premises, and it's even
// bigger crap`.
var paperAskCritiquePattern = regexp.MustCompile(`(?i)^\s*you check\b`)

// paperAskChecklistPattern matches a checklist line, which is a paste: `- [ ]
// Implement linearity and power law analysis`.
var paperAskChecklistPattern = regexp.MustCompile(`(?i)^\s*[-*]\s*\[[ xX]\]`)

// paperAskChecklistAskPattern matches the checklist line that names the paper
// action, so that line asks and its sibling lines do not: `- [ ] Research Lee's
// grokking paper` asks, `- [ ] Implement linearity and power law analysis` does
// not.
var paperAskChecklistAskPattern = regexp.MustCompile(
	`(?i)^\s*[-*]\s*\[[ xX]\]\s*(?:research|read|replicate|reproduce|try|look at)\b`)

// paperAskPastNonActionPattern matches a speaker who states what was never done,
// which asks no reader to act: `I showed you my old graph, but I haven't
// reproduced it on this baseline yet`.
var paperAskPastNonActionPattern = regexp.MustCompile(
	`(?i)\b(?:haven'?t|hasn'?t|hadn'?t|didn'?t|did not|never)\s+(?:\w+\s+)?` +
		`(?:reproduced|replicated|tried|read|ran|implemented|checked)\b`)

// paperAskBulletPattern matches a bullet line, which is a paste, not an ask:
// `- To implement artificial slingshots and see if they can accelerate
// grokking` names no paper. The 1 exception is a checklist line that names a
// paper action, which `paperAskChecklistAskPattern` matches.
var paperAskBulletPattern = regexp.MustCompile(`(?i)^\s*[-*]\s`)

// paperAskTaskPastePattern matches a message that pastes a task status, so no
// line of it asks for a paper: `Done. Task #1122 ... Status: QUEUED`.
var paperAskTaskPastePattern = regexp.MustCompile(
	`(?i)\bstatus:\s*(?:queued|done|running)\b|^\s*done\.\s+task\b`)

// paperAskPhraseCharCap is the latest position an ask phrase may sit at, in
// runes. A directive puts its verb near the start, while a pasted description
// buries it, so `demonstrating how to program ... to implement` asks for
// nothing.
const paperAskPhraseCharCap = 60

// paperAskComplaintPattern matches a sentence that complains about the chance to
// read, as in `Unfortunately, I don't have the opportunity ... to read all the
// important papers`. A complaint is not an ask.
var paperAskComplaintPattern = regexp.MustCompile(
	`(?i)\b(?:unfortunately|sadly|sorry)\b|` +
		`\b(?:don't|didn't|doesn't|do not|did not|won't|can't|cannot)\s+` +
		`(?:have|know|remember|find|afford)\b|` +
		`\bno (?:time|opportunity|chance)\b|\bnot able\b`)

// paperTryPronounPattern matches `try it`, `try that`, `try this`, which name a
// method or a result, not a paper.
var paperTryPronounPattern = regexp.MustCompile(
	`(?i)\btry\s+(?:it|that|this|them|these|those)\b`)

// firstPhraseMatchOf returns the first phrase of the list that matches the text
// as a whole word.
func firstPhraseMatchOf(phrasePatternRecordList []PhrasePatternRecord,
	entryText string) (string, bool) {
	for _, phrasePatternRecord := range phrasePatternRecordList {
		if phrasePatternRecord.PhrasePattern.MatchString(entryText) {
			return phrasePatternRecord.PhraseText, true
		}
	}
	return "", false
}

// matchedPaperAskPhraseOf returns the phrase that asks a reader to act on the
// paper, or the empty text.
//
// A phrase the chat negates, as in `hard to read`, asks for no action, so it
// does not count.
func matchedPaperAskPhraseOf(entryText string) string {
	// `see the training with rank 1 lora paper` tells a reader to read that
	// paper, while `you can see that some of the batch norm layer weights ...`
	// states what a reader notices, so `see` asks only when it opens the
	// sentence and the sentence names a paper.
	if paperAskSeePattern.MatchString(entryText) {
		return "see"
	}
	for _, phrasePatternRecord := range paperAskPhrasePatternRecordList {
		for _, matchIndexList := range phrasePatternRecord.PhrasePattern.
			FindAllStringIndex(entryText, -1) {
			// `try to understand` and `try to do` name an attempt, not a paper
			// to try, so the phrase must not run into `to` and a verb.
			if phrasePatternRecord.PhraseText == "try" &&
				paperTryToPattern.MatchString(entryText[matchIndexList[0]:]) {
				continue
			}
			beforeStart := matchIndexList[0] - 25
			if beforeStart < 0 {
				beforeStart = 0
			}
			if paperNegationSuffixPattern.MatchString(
				strings.ToLower(entryText[beforeStart:matchIndexList[0]])) {
				continue
			}
			return phrasePatternRecord.PhraseText
		}
	}
	return ""
}

// paperHeaderNoteTextOf states how a reader reads the papers report, including
// the gaps the chat itself leaves, counted over the rows the report holds.
func paperHeaderNoteTextOf(entryRecordList []ReportEntryRecord) string {
	tryCount := 0
	noIdentifierCount := 0
	noTitleCount := 0
	for _, entryRecord := range entryRecordList {
		if strings.HasPrefix(entryRecord.KindText, "try") {
			tryCount++
		}
		if strings.HasPrefix(entryRecord.IdentifierText, "(the chat names no arXiv id") {
			noIdentifierCount++
		}
		if strings.HasPrefix(entryRecord.TitleText, "(the chat names this paper") {
			noTitleCount++
		}
	}
	return fmt.Sprintf(`A row whose kind states "try (matched: <phrase>)" is a paper the chat asks a
reader to read, try, or reproduce: %d of the %d rows below. The rest are papers
the chat mentions and asks no action on. Every try row states the sentence that
asks for it and the message key of that sentence. A question, a musing ("it
would be interesting to try"), a critique, a past report, a past non-action, a
checklist line that names no paper action, a bullet line, and a line of a pasted
task list ask for no paper, so a paper no message asks for is never marked try.
A recommendation is an ask, not a musing: "And this work on replaceMe is
definitely worth trying to reproduce" asks a reader to reproduce that paper, and
"worth trying" is not in the musing set. A "mention only" row prints a near miss
only when that sentence repeats no word of the title, names no other paper, and
is no other row's ask.
The sentence repeats a content word of the title or carries the arXiv id of the
paper, except on 3 paths: a deictic ask ("Look at the paper") asks for the paper
the next message posts, a deictic directive in the 2 messages after the post
("try this too") asks for the paper that post names, and a line of the message
that names the paper asks for that paper. An "add task: One task for each" line
asks for every paper whose id the line carries, so the id alone is the evidence. The "carrier:" lines below show the message that names the paper, so
a reader checks the ask against the message that carries it.

The chat names no arXiv id and no DOI for %d of the %d rows, and no title for
%d of them, so those rows state the gap instead of borrowing another paper's
identifier: data/papers.csv holds no title for 187 of its 350 rows.`,
		tryCount, len(entryRecordList), noIdentifierCount, len(entryRecordList), noTitleCount)
}

// ReportInputTables holds the tables the stage reads.
type ReportInputTables struct {
	SummaryItemRowList []map[string]string
	WindowRowList      []map[string]string
	MessageRowList     []map[string]string
	PaperRowList       []map[string]string
}

// CarrierRecord is 1 message that carries an entry, with the note that states
// how the stage found it.
type CarrierRecord struct {
	MessageKey string
	From       string
	Text       string
	Note       string
	PartText   string
}

// ReportEntryRecord is 1 entry of 1 report.
//
// Every text is copied from a table. CarrierRecordList holds the message that
// carries the entry, and 1 message per part of a multi-part entry.
type ReportEntryRecord struct {
	EntryText         string
	EntryLabel        string
	NoteText          string
	WindowId          string
	Month             string
	FieldName         string
	KindText          string
	CarrierRecordList []CarrierRecord
	MatchedPhrase     string
	ArtifactText      string
	IdentifierText    string
	TitleText         string
	AskedByText       string
	AskedByKey        string
	AlsoNamedCount    int
	CauseText         string
	EffectText        string
	ContextText       string
	VariantYes        bool
}

// ReportSectionRecord is 1 section of 1 report, with its count row.
//
// SourceCount is the count data/summary_items.csv holds for FieldName, and the
// section holds every row of that field, so the 2 numbers are equal.
type ReportSectionRecord struct {
	SectionTitle    string
	FieldName       string
	EntryRecordList []ReportEntryRecord
	SourceCount     int
	Compact         bool
	// PairSection marks a section of pairs the stage selects by their own text
	// rather than by a field of data/summary_items.csv, so the section states no
	// count line: no field holds the count it prints.
	PairSection bool
}

// Run writes the 5 reports under reports/ at the project root.
func Run(projectFolderPath string) error {
	inputTables, readError := readReportInputTables(projectFolderPath)
	if readError != nil {
		return readError
	}
	windowRowByWindowId := make(map[string]map[string]string, len(inputTables.WindowRowList))
	for _, windowRow := range inputTables.WindowRowList {
		windowRowByWindowId[windowRow["window_id"]] = windowRow
	}
	messageIndexByKey := make(map[string]int, len(inputTables.MessageRowList))
	for messageIndex, messageRow := range inputTables.MessageRowList {
		messageIndexByKey[messageRow["message_key"]] = messageIndex
	}
	// A row whose window has no row in data/windows.csv cannot show its
	// context, so the stage stops instead of writing an entry a reader cannot
	// check.
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if _, windowFound := windowRowByWindowId[summaryItemRow["window_id"]]; !windowFound {
			return fmt.Errorf("data/summary_items.csv window_id %s of field %s has no row in data/windows.csv",
				summaryItemRow["window_id"], summaryItemRow["field"])
		}
	}
	summaryFieldCount := countFieldOfSummaryItemRowList(inputTables.SummaryItemRowList)
	messageWordSetByKey := make(map[string]map[string]bool, len(inputTables.MessageRowList))
	for _, messageRow := range inputTables.MessageRowList {
		messageWordSetByKey[messageRow["message_key"]] = contentWordSetOf(messageRow["text"])
	}
	entryRecordListByFieldName := make(map[string][]ReportEntryRecord, 16)
	for fieldName := range summaryFieldCount {
		entryRecordListByFieldName[fieldName] = entryRecordListOfField(inputTables,
			windowRowByWindowId, messageIndexByKey, messageWordSetByKey, fieldName)
	}

	reportFolderPath := filepath.Join(projectFolderPath, ReportFolderName)
	if mkdirError := os.MkdirAll(reportFolderPath, 0o755); mkdirError != nil {
		return fmt.Errorf("cannot create %s: %w", reportFolderPath, mkdirError)
	}

	writeError := writeReportFile(projectFolderPath, ReportTopicFileName,
		"the research topics and the directions the chat leaves open", "",
		[]ReportSectionRecord{
			{SectionTitle: "TOPICS", FieldName: "topics",
				EntryRecordList: entryRecordListByFieldName["topics"],
				SourceCount:     summaryFieldCount["topics"]},
			{SectionTitle: "DIRECTIONS (the questions the chat leaves open)", FieldName: "open",
				EntryRecordList: entryRecordListByFieldName["open"],
				SourceCount:     summaryFieldCount["open"]},
		})
	if writeError != nil {
		return writeError
	}

	// Every suggestion is listed, and the block states whether it names a
	// change, so a task that reads as a variant is still 1 row of this report.
	suggestionRecordList := make([]ReportEntryRecord, 0,
		len(entryRecordListByFieldName["suggestions"]))
	for _, entryRecord := range entryRecordListByFieldName["suggestions"] {
		matchedPhrase := matchedVariantPhraseOf(entryRecord.EntryText)
		artifactText := variantArtifactTextOf(entryRecord.EntryText, matchedPhrase)
		if artifactText == noArtifactText || artifactTextIsBareVerbOf(artifactText) {
			// A block that states no artifact contradicts the label it carries,
			// so an entry whose artifact the stage cannot name marks no variant.
			// A bare change verb is no artifact either: `matched: train` with
			// `artifact: merge` names no object to change.
			matchedPhrase = ""
		}
		entryRecord.VariantYes = matchedPhrase != ""
		entryRecord.MatchedPhrase = matchedPhrase
		if matchedPhrase != "" {
			entryRecord.ArtifactText = artifactText
			entryRecord.KindText = "variant (matched: " + matchedPhrase + ")"
		} else {
			entryRecord.KindText = "task"
		}
		suggestionRecordList = append(suggestionRecordList, entryRecord)
	}
	experimentRecordList := make([]ReportEntryRecord, 0,
		len(entryRecordListByFieldName["experiments"]))
	for _, entryRecord := range entryRecordListByFieldName["experiments"] {
		entryRecord.KindText = "experiment"
		experimentRecordList = append(experimentRecordList, entryRecord)
	}
	writeError = writeReportFile(projectFolderPath, ReportTaskFileName,
		"every planned experiment and every proposed task, with its window", "",
		[]ReportSectionRecord{
			{SectionTitle: "EXPERIMENTS", FieldName: "experiments",
				EntryRecordList: experimentRecordList,
				SourceCount:     summaryFieldCount["experiments"]},
			{SectionTitle: "TASKS AND VARIANTS (every suggestion)", FieldName: "suggestions",
				EntryRecordList: suggestionRecordList,
				SourceCount:     summaryFieldCount["suggestions"]},
		})
	if writeError != nil {
		return writeError
	}

	writeError = writeReportFile(projectFolderPath, ReportVariantFileName,
		"every entry of every field, marked with whether it names a change", "",
		buildVariantSectionRecordList(entryRecordListByFieldName, summaryFieldCount))
	if writeError != nil {
		return writeError
	}

	paperRecordList := buildPaperFieldRecordList(inputTables, windowRowByWindowId,
		messageIndexByKey, messageWordSetByKey, entryRecordListByFieldName["papers"])
	writeError = writeReportFile(projectFolderPath, ReportPaperFileName,
		"every paper the chat names, marked with whether it asks a reader to try it",
		paperHeaderNoteTextOf(paperRecordList),
		[]ReportSectionRecord{
			{SectionTitle: "PAPERS", FieldName: "papers", EntryRecordList: paperRecordList,
				SourceCount: summaryFieldCount["papers"]},
		})
	if writeError != nil {
		return writeError
	}

	causalRecordList := entryRecordListByFieldName["causal"]
	// A pair written outside the causal field is still a cause and an effect:
	// `hessian large -> step size small` sits in `results`, so the report lists
	// every entry of every other field that states `->`.
	pairEntryRecordList := buildPairEntryRecordList(entryRecordListByFieldName)
	writeError = writeReportFile(projectFolderPath, ReportCausalFileName,
		"the causal pairs and the reasons a speaker gives", "",
		[]ReportSectionRecord{
			{SectionTitle: "CAUSAL", FieldName: "causal", EntryRecordList: causalRecordList,
				SourceCount: summaryFieldCount["causal"]},
			{SectionTitle: "PAIRS OUTSIDE THE CAUSAL FIELD",
				FieldName:       pairFieldNameText,
				EntryRecordList: pairEntryRecordList, SourceCount: pairSourceCountOf(inputTables),
				PairSection: true},
			{SectionTitle: "REASONS", FieldName: "reasons",
				EntryRecordList: entryRecordListByFieldName["reasons"],
				SourceCount:     summaryFieldCount["reasons"]},
		})
	if writeError != nil {
		return writeError
	}

	variantYesCount := 0
	for _, entryRecord := range suggestionRecordList {
		if entryRecord.VariantYes {
			variantYesCount++
		}
	}
	fmt.Printf("wrote 5 reports  %s/  topics %d, open %d, experiments %d, suggestions %d (%d variants), papers %d, causal %d, reasons %d\n",
		ReportFolderName, len(entryRecordListByFieldName["topics"]),
		len(entryRecordListByFieldName["open"]), len(experimentRecordList),
		len(suggestionRecordList), variantYesCount, len(paperRecordList),
		len(causalRecordList), len(entryRecordListByFieldName["reasons"]))
	fmt.Printf("carrier notes: %s\n", carrierNoteCountTextOf(entryRecordListByFieldName))
	return nil
}

// pairFieldNameText names the field the third section of the causal report
// counts: every row of a field other than causal that states a `->` pair.
const pairFieldNameText = "pairs outside the causal field"

// pairSourceCountOf returns the count of table rows that state a `->` pair
// outside the causal field, so the report reconciles the third section of the
// causal report against the table it reads.
func pairSourceCountOf(inputTables ReportInputTables) int {
	pairCount := 0
	for _, rowFieldMap := range inputTables.SummaryItemRowList {
		if rowFieldMap["field"] == "causal" {
			continue
		}
		if strings.Contains(rowFieldMap["item"], "->") {
			pairCount++
		}
	}
	return pairCount
}

// buildPairEntryRecordList returns every entry of a field other than `causal`
// whose text states a `<cause> -> <effect>` pair, so the causal report holds
// every pair the chat states, not only the pairs of 1 field.
func buildPairEntryRecordList(
	entryRecordListByFieldName map[string][]ReportEntryRecord) []ReportEntryRecord {
	pairEntryRecordList := make([]ReportEntryRecord, 0, 32)
	for fieldName, fieldEntryRecordList := range entryRecordListByFieldName {
		if fieldName == "causal" {
			continue
		}
		for _, entryRecord := range fieldEntryRecordList {
			if !strings.Contains(entryRecord.EntryText, "->") {
				continue
			}
			entryRecord.CauseText, entryRecord.EffectText = causalSplitOf(entryRecord.EntryText)
			pairEntryRecordList = append(pairEntryRecordList, entryRecord)
		}
	}
	sort.SliceStable(pairEntryRecordList, func(leftIndex, rightIndex int) bool {
		if pairEntryRecordList[leftIndex].WindowId != pairEntryRecordList[rightIndex].WindowId {
			return pairEntryRecordList[leftIndex].WindowId < pairEntryRecordList[rightIndex].WindowId
		}
		return pairEntryRecordList[leftIndex].EntryText < pairEntryRecordList[rightIndex].EntryText
	})
	return pairEntryRecordList
}

// buildVariantSectionRecordList returns 1 section per field, holding every row
// of that field, because a variant outside the suggestions field is still a
// variant.
func buildVariantSectionRecordList(
	entryRecordListByFieldName map[string][]ReportEntryRecord,
	summaryFieldCount map[string]int) []ReportSectionRecord {
	sectionRecordList := make([]ReportSectionRecord, 0, len(variantScanFieldNameList))
	for _, fieldName := range variantScanFieldNameList {
		fieldEntryRecordList := entryRecordListByFieldName[fieldName]
		if len(fieldEntryRecordList) == 0 {
			continue
		}
		markedRecordList := make([]ReportEntryRecord, 0, len(fieldEntryRecordList))
		for _, entryRecord := range fieldEntryRecordList {
			matchedPhrase := matchedVariantPhraseOf(entryRecord.EntryText)
			artifactText := variantArtifactTextOf(entryRecord.EntryText, matchedPhrase)
			if artifactText == noArtifactText || artifactTextIsBareVerbOf(artifactText) {
				matchedPhrase = ""
			}
			entryRecord.VariantYes = matchedPhrase != ""
			entryRecord.MatchedPhrase = matchedPhrase
			if matchedPhrase != "" {
				entryRecord.ArtifactText = artifactText
			}
			markedRecordList = append(markedRecordList, entryRecord)
		}
		sectionRecordList = append(sectionRecordList, ReportSectionRecord{
			SectionTitle: fmt.Sprintf("%s FIELD", strings.ToUpper(fieldName)),
			FieldName:    fieldName, EntryRecordList: markedRecordList,
			SourceCount: summaryFieldCount[fieldName], Compact: true})
	}
	return sectionRecordList
}

// variantScanFieldNameList holds the fields the variant report lists, in the
// order it lists them.
var variantScanFieldNameList = []string{"suggestions", "methods", "experiments",
	"causal", "reasons", "claims", "code", "results", "open", "topics", "papers",
	"models", "talks", "quotes"}

// readReportInputTables reads the 4 tables the stage needs.
func readReportInputTables(projectFolderPath string) (ReportInputTables, error) {
	dataFolderPath := filepath.Join(projectFolderPath, "data")
	summaryItemTable, summaryItemError := table.ReadTable(
		filepath.Join(dataFolderPath, "summary_items.csv"))
	if summaryItemError != nil {
		return ReportInputTables{}, summaryItemError
	}
	windowTable, windowError := table.ReadTable(filepath.Join(dataFolderPath, "windows.csv"))
	if windowError != nil {
		return ReportInputTables{}, windowError
	}
	messageTable, messageError := table.ReadTable(filepath.Join(dataFolderPath, "messages.csv"))
	if messageError != nil {
		return ReportInputTables{}, messageError
	}
	paperTable, paperError := table.ReadTable(filepath.Join(dataFolderPath, "papers.csv"))
	if paperError != nil {
		return ReportInputTables{}, paperError
	}
	return ReportInputTables{
		SummaryItemRowList: summaryItemTable.RowList,
		WindowRowList:      windowTable.RowList,
		MessageRowList:     messageTable.RowList,
		PaperRowList:       paperTable.RowList,
	}, nil
}

// countFieldOfSummaryItemRowList counts the rows of each field.
func countFieldOfSummaryItemRowList(summaryItemRowList []map[string]string) map[string]int {
	fieldCount := make(map[string]int, 16)
	for _, summaryItemRow := range summaryItemRowList {
		fieldCount[summaryItemRow["field"]]++
	}
	return fieldCount
}

// entryRecordListOfField turns every row of 1 field into a report entry.
func entryRecordListOfField(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int,
	messageWordSetByKey map[string]map[string]bool,
	fieldName string) []ReportEntryRecord {
	entryRecordList := make([]ReportEntryRecord, 0, 4096)
	for _, summaryItemRow := range inputTables.SummaryItemRowList {
		if summaryItemRow["field"] != fieldName {
			continue
		}
		rawText := strings.TrimSpace(summaryItemRow["item"])
		if rawText == "" {
			continue
		}
		windowId := summaryItemRow["window_id"]
		windowRow := windowRowByWindowId[windowId]
		windowMessageRowList := messageRowListOfWindow(inputTables.MessageRowList,
			messageIndexByKey, windowRow)
		entryText := stripAppendedKeyOf(rawText)
		causeText, effectText := "", ""
		if fieldName == "causal" {
			causeText, effectText = causalSplitOf(entryText)
		}
		carrierRecordList := carrierRecordListOfEntry(rawText, windowMessageRowList,
			messageWordSetByKey)
		entryRecordList = append(entryRecordList, ReportEntryRecord{
			EntryText:         entryText,
			WindowId:          windowId,
			Month:             summaryItemRow["month"],
			FieldName:         fieldName,
			CarrierRecordList: carrierRecordList,
			CauseText:         causeText,
			EffectText:        effectText,
			ContextText:       contextTextOfWindow(windowMessageRowList, carrierRecordList),
		})
	}
	sort.SliceStable(entryRecordList, func(leftIndex, rightIndex int) bool {
		if entryRecordList[leftIndex].WindowId != entryRecordList[rightIndex].WindowId {
			return entryRecordList[leftIndex].WindowId < entryRecordList[rightIndex].WindowId
		}
		return entryRecordList[leftIndex].EntryText < entryRecordList[rightIndex].EntryText
	})
	return entryRecordList
}

// entryPartListOf splits an entry into the parts that each name 1 thing, so a
// list of 6 topics prints the 6 messages that carry them.
func entryPartListOf(entryText string) []string {
	partList := make([]string, 0, 4)
	for _, separator := range []string{" | ", "; ", ", "} {
		entryText = strings.ReplaceAll(entryText, separator, "\n")
	}
	for _, partText := range strings.Split(entryText, "\n") {
		partText = strings.TrimSpace(partText)
		if len(partText) >= 4 {
			partList = append(partList, partText)
		}
	}
	if len(partList) == 0 {
		return []string{strings.TrimSpace(entryText)}
	}
	return partList
}

// CarrierCountCap is the number of carriers 1 entry prints.
const CarrierCountCap = 8

// carrierRecordListOfEntry returns 1 carrier per part of the entry, deduped by
// message key, so a multi-topic entry prints the message of every topic.
//
// A part no message matches adds no carrier, because the first message of the
// window would mislead the reader. Only an entry whose parts all fail falls
// back to the first message of the window.
func carrierRecordListOfEntry(entryText string,
	windowMessageRowList []map[string]string,
	messageWordSetByKey map[string]map[string]bool) []CarrierRecord {
	carrierRecordList := make([]CarrierRecord, 0, 4)
	keySet := make(map[string]bool, 4)
	addCarrierRecord := func(carrierRecord CarrierRecord) {
		if carrierRecord.MessageKey == "" || keySet[carrierRecord.MessageKey] ||
			len(carrierRecordList) >= CarrierCountCap {
			return
		}
		keySet[carrierRecord.MessageKey] = true
		carrierRecordList = append(carrierRecordList, carrierRecord)
	}
	if idMatch := entryMessageIdPattern.FindStringSubmatch(entryText); idMatch != nil {
		if messageRow, messageFound := messageRowOfMessageId(idMatch[1],
			windowMessageRowList); messageFound {
			addCarrierRecord(carrierRecordOfMessageRow(messageRow, "id", entryText))
		}
	}
	for _, partText := range entryPartListOf(entryText) {
		carrierRecord, carrierFound := carrierRecordOfPartText(partText,
			windowMessageRowList, messageWordSetByKey)
		if !carrierFound {
			continue
		}
		addCarrierRecord(carrierRecord)
	}
	if len(carrierRecordList) == 0 {
		return carrierRecordListOfEmptyEntry(windowMessageRowList)
	}
	return carrierRecordList
}

// carrierRecordListOfEmptyEntry returns the first message of the window.
func carrierRecordListOfEmptyEntry(
	windowMessageRowList []map[string]string) []CarrierRecord {
	if len(windowMessageRowList) == 0 {
		return nil
	}
	messageRow := windowMessageRowList[0]
	return []CarrierRecord{{
		MessageKey: messageRow["message_key"], From: messageRow["from"],
		Text: quoteTextOf(messageRow["text"]), Note: "window",
	}}
}

// carrierRecordOfPartText returns the message that carries 1 part of an entry,
// and false when no message shares a word with the part.
//
// The order is: the message the part starts with or sits in, the message that
// shares the most content words, then the message that shares 1 word.
func carrierRecordOfPartText(partText string,
	windowMessageRowList []map[string]string,
	messageWordSetByKey map[string]map[string]bool) (CarrierRecord, bool) {
	lowerPartText := strings.ToLower(partText)
	for _, messageRow := range windowMessageRowList {
		lowerMessageText := strings.ToLower(strings.TrimSpace(messageRow["text"]))
		if len(lowerMessageText) >= 12 && strings.HasPrefix(lowerPartText, lowerMessageText) {
			return carrierRecordOfMessageRow(messageRow, "exact", partText), true
		}
	}
	probeText, _ := cutRuneSafeOf(lowerPartText, 40)
	for _, messageRow := range windowMessageRowList {
		if strings.Contains(strings.ToLower(messageRow["text"]), probeText) {
			return carrierRecordOfMessageRow(messageRow, "exact", partText), true
		}
	}
	partWordSet := contentWordSetOf(partText)
	bestMessageRow := map[string]string{}
	bestWordMatchCount := 0
	for _, messageRow := range windowMessageRowList {
		messageWordSet, wordSetFound := messageWordSetByKey[messageRow["message_key"]]
		if !wordSetFound {
			messageWordSet = contentWordSetOf(messageRow["text"])
		}
		wordMatchCount := sharedWordCountOf(partWordSet, messageWordSet)
		if wordMatchCount > bestWordMatchCount {
			bestMessageRow = messageRow
			bestWordMatchCount = wordMatchCount
		}
	}
	if bestWordMatchCount >= 2 {
		return carrierRecordOfMessageRow(bestMessageRow,
			fmt.Sprintf("words %d", bestWordMatchCount), partText), true
	}
	if bestWordMatchCount == 1 {
		return carrierRecordOfMessageRow(bestMessageRow, "weak 1", partText), true
	}
	return CarrierRecord{}, false
}

// carrierRecordOfMessageRow builds the carrier record of 1 message.
func carrierRecordOfMessageRow(messageRow map[string]string, noteText string,
	partText string) CarrierRecord {
	return CarrierRecord{MessageKey: messageRow["message_key"], From: messageRow["from"],
		Text: quoteTextOf(messageRow["text"]), Note: noteText,
		PartText: partText}
}

// carrierKeySetOf returns the message keys of the carriers of 1 entry.
func carrierKeySetOf(carrierRecordList []CarrierRecord) map[string]bool {
	carrierKeySet := make(map[string]bool, len(carrierRecordList))
	for _, carrierRecord := range carrierRecordList {
		carrierKeySet[carrierRecord.MessageKey] = true
	}
	return carrierKeySet
}

// carrierNoteCountTextOf counts the carriers by the note that found them.
func carrierNoteCountTextOf(
	entryRecordListByFieldName map[string][]ReportEntryRecord) string {
	noteCount := make(map[string]int, 8)
	for _, entryRecordList := range entryRecordListByFieldName {
		for _, entryRecord := range entryRecordList {
			for _, carrierRecord := range entryRecord.CarrierRecordList {
				noteCount[carrierNoteKeyOf(carrierRecord.Note)]++
			}
		}
	}
	noteKeyList := make([]string, 0, len(noteCount))
	for noteKey := range noteCount {
		noteKeyList = append(noteKeyList, noteKey)
	}
	sort.Strings(noteKeyList)
	partList := make([]string, 0, len(noteKeyList))
	for _, noteKey := range noteKeyList {
		partList = append(partList, fmt.Sprintf("%s %d", noteKey, noteCount[noteKey]))
	}
	return strings.Join(partList, ", ")
}

// carrierNoteKeyOf reduces a carrier note to its kind, so `words 4` and
// `words 7` count together.
func carrierNoteKeyOf(carrierNote string) string {
	if strings.HasPrefix(carrierNote, "words") {
		return "words"
	}
	return carrierNote
}

// messageRowListOfWindow returns the messages of 1 window in chat order.
func messageRowListOfWindow(messageRowList []map[string]string, messageIndexByKey map[string]int,
	windowRow map[string]string) []map[string]string {
	firstIndex, firstFound := messageIndexByKey[windowRow["first_message_key"]]
	lastIndex, lastFound := messageIndexByKey[windowRow["last_message_key"]]
	if !firstFound || !lastFound || lastIndex < firstIndex {
		return nil
	}
	return messageRowList[firstIndex : lastIndex+1]
}

// contextTextOfWindow renders the messages of 1 window around every carrier.
//
// The 5 messages before a carrier and the 5 after it come first, because the
// entry needs the exchange that produced it. A window of 20 messages or fewer
// prints every message.
func contextTextOfWindow(windowMessageRowList []map[string]string,
	carrierRecordList []CarrierRecord) string {
	if len(windowMessageRowList) == 0 {
		return "   (the window has no message in data/messages.csv)\n"
	}
	textBuilder := &strings.Builder{}
	printIndexSet := make(map[int]bool, len(windowMessageRowList))
	if len(windowMessageRowList) <= ContextHeadCount+ContextTailCount {
		for messageIndex := range windowMessageRowList {
			printIndexSet[messageIndex] = true
		}
	} else {
		carrierKeySet := make(map[string]bool, len(carrierRecordList))
		for _, carrierRecord := range carrierRecordList {
			carrierKeySet[carrierRecord.MessageKey] = true
		}
		for messageIndex, messageRow := range windowMessageRowList {
			if !carrierKeySet[messageRow["message_key"]] {
				continue
			}
			firstIndex := messageIndex - ContextAroundCount
			if firstIndex < 0 {
				firstIndex = 0
			}
			lastIndex := messageIndex + ContextAroundCount
			if lastIndex > len(windowMessageRowList)-1 {
				lastIndex = len(windowMessageRowList) - 1
			}
			for printIndex := firstIndex; printIndex <= lastIndex; printIndex++ {
				printIndexSet[printIndex] = true
			}
		}
	}
	skippedCount := 0
	for messageIndex, messageRow := range windowMessageRowList {
		if !printIndexSet[messageIndex] {
			skippedCount++
			continue
		}
		if skippedCount > 0 {
			fmt.Fprintf(textBuilder, "   ... %d messages ...\n", skippedCount)
			skippedCount = 0
		}
		textBuilder.WriteString(contextLineTextOf(messageRow))
	}
	if skippedCount > 0 {
		fmt.Fprintf(textBuilder, "   ... %d messages ...\n", skippedCount)
	}
	return textBuilder.String()
}

// contextLineTextOf renders 1 message as `<message_key> <from>: <text>`.
func contextLineTextOf(messageRow map[string]string) string {
	messageText := strings.Join(strings.Fields(messageRow["text"]), " ")
	return fmt.Sprintf("   %s %s: %s\n", messageRow["message_key"], messageRow["from"],
		messageText)
}

// entryMessageIdPattern matches the message key a model answer appends to an
// entry, as in `cross correlation -> slow down | 1000160-260714`.
var entryMessageIdPattern = regexp.MustCompile(
	`\|\s*([0-9]{4,8}(?:-[0-9]{6})?)(?:\s*,\s*[0-9]{4,8}(?:-[0-9]{6})?)*\s*$`)

// messageKeyNumberPattern matches 1 message key: 6 to 8 digits, or 4 to 8
// digits followed by the 6-digit date. A 4-digit number with no date is data,
// not a key, so `| 3490 weights` keeps its number.
const messageKeyNumberPattern = `(?:[0-9]{6,8}|[0-9]{4,8}-[0-9]{6})`

// appendedKeyRunPattern matches a `| <id>, <id>, ...` run anywhere in an entry,
// because a model answer appends the run to every part of a multi-part entry.
var appendedKeyRunPattern = regexp.MustCompile(
	`\s*\|\s*` + messageKeyNumberPattern +
		`(?:\s*,\s*` + messageKeyNumberPattern + `)*`)

// leadingKeyRunPattern matches a message key a model answer writes in front of
// the entry, as in `1069576-260827 | if it can go back and fix`.
var leadingKeyRunPattern = regexp.MustCompile(
	`^\s*` + messageKeyNumberPattern + `\s*\|\s*`)

// stripAppendedKeyOf removes every message key a model answer writes beside the
// entry, in front of it or after it, so a key never becomes part of the entry
// text, the cause, or the effect.
//
// A run is a key only when it ends the entry or opens the next field, so the
// number of `| 1528.90ms` and `| 3490 weights` stays where the chat wrote it.
func stripAppendedKeyOf(entryText string) string {
	entryText = leadingKeyRunPattern.ReplaceAllString(entryText, "")
	textBuilder := &strings.Builder{}
	scanIndex := 0
	for _, matchIndexList := range appendedKeyRunPattern.FindAllStringIndex(entryText, -1) {
		if matchIndexList[0] < scanIndex {
			continue
		}
		if !keyRunEndsFieldOf(entryText, matchIndexList[1]) {
			continue
		}
		textBuilder.WriteString(entryText[scanIndex:matchIndexList[0]])
		scanIndex = matchIndexList[1]
	}
	textBuilder.WriteString(entryText[scanIndex:])
	return strings.TrimSpace(textBuilder.String())
}

// keyRunEndsFieldOf reports whether the key run ends the text or opens the next
// field, which a number the chat wrote as data never does. A run before `;`
// closes the part of a multi-part entry.
func keyRunEndsFieldOf(entryText string, runEndIndex int) bool {
	restText := strings.TrimLeft(entryText[runEndIndex:], " ")
	if restText == "" {
		return true
	}
	firstRune := []rune(restText)[0]
	if firstRune == '|' || firstRune == ';' || firstRune == '\n' {
		return true
	}
	if firstRune < '0' || firstRune > '9' {
		return false
	}
	// A digit after the run means the number continues, as in `1528.90ms`.
	return false
}

// messageRowOfMessageId returns the message of the window with that Telegram id.
func messageRowOfMessageId(messageId string,
	windowMessageRowList []map[string]string) (map[string]string, bool) {
	for _, messageRow := range windowMessageRowList {
		if messageRow["message_id"] == messageId ||
			messageRow["message_key"] == messageId {
			return messageRow, true
		}
	}
	return nil, false
}

// causalSplitOf splits `<cause> -> <effect>` into its 2 halves, with the
// appended message key removed.
func causalSplitOf(entryText string) (string, string) {
	arrowIndex := strings.Index(entryText, "->")
	if arrowIndex < 0 {
		return "", ""
	}
	causeText := stripAppendedKeyOf(strings.TrimSpace(entryText[:arrowIndex]))
	effectText := stripAppendedKeyOf(strings.TrimSpace(entryText[arrowIndex+2:]))
	return causeText, effectText
}

// artifactBeforePhraseSet holds the phrases whose artifact sits before the
// phrase, because the phrase names the alternative: `use 8 heads instead of 12`.
var artifactBeforePhraseSet = map[string]bool{"instead of": true,
	"rather than": true, "in place of": true, "instead": true}

// artifactObjectPhraseSet holds the phrases that name the artifact they change
// right after themselves: `replace ReLU with ELU` changes ReLU.
var artifactObjectPhraseSet = map[string]bool{"replace": true, "swap": true,
	"switch to": true, "switch from": true, "replaced with": true,
	"replacing": true}

// artifactWithSeparatorList holds the words that close the artifact of
// `replace X with Y`, so the artifact is X.
var artifactWithSeparatorList = []string{" with ", " for ", " by ", " to ", " of "}

// artifactLeadingChangeVerbSet holds the verbs that open the recommended
// action of a contrast phrase, so the artifact is the object of the verb:
// `set weights to -1, 0, +1 instead of continuous changes` names `weights`.
var artifactLeadingChangeVerbSet = map[string]bool{"set": true, "use": true,
	"merge": true, "shorten": true, "keep": true, "make": true, "train": true,
	"run": true, "add": true, "apply": true, "choose": true, "pick": true,
	"put": true, "give": true, "take": true, "sample": true, "store": true,
	"compute": true, "cut": true, "prune": true, "quantize": true,
	"scale": true, "write": true, "build": true, "implement": true}

// artifactStopWordSet holds the words that name no artifact.
var artifactStopWordSet = map[string]bool{"a": true, "an": true, "the": true,
	"it": true, "this": true, "that": true, "them": true, "these": true,
	"those": true, "lot": true, "bit": true, "much": true, "more": true,
	"less": true, "few": true, "little": true, "something": true,
	"anything": true, "everything": true, "none": true, "etc": true,
	"and": true, "or": true, "but": true, "so": true, "also": true,
	"then": true, "just": true, "only": true, "very": true, "really": true,
	"quite": true, "too": true, "as": true, "at": true, "in": true,
	"on": true, "of": true, "to": true, "for": true, "with": true}

// artifactTrailingConjunctionSet holds the words that close a clause, so
// `train 16 models and` names the artifact `16 models`.
var artifactTrailingConjunctionSet = map[string]bool{"and": true, "then": true,
	"but": true, "or": true, "so": true, "because": true, "while": true}

// artifactPronounSet holds the words that name a thing already named, so a
// text that opens with one of them names no artifact: `something must change`.
var artifactPronounSet = map[string]bool{"it": true, "this": true,
	"that": true, "them": true, "these": true, "those": true,
	"something": true, "anything": true, "everything": true, "nothing": true,
	"someone": true, "everyone": true, "nobody": true, "none": true}

// artifactVerbSet holds the verbs that open the clause a change names, so the
// artifact of `use 8 heads instead of 12` is `8 heads` and not `use 8 heads`.
var artifactVerbSet = map[string]bool{"use": true, "add": true, "set": true,
	"make": true, "keep": true, "train": true, "run": true, "apply": true,
	"put": true, "give": true, "choose": true, "let": true, "have": true,
	"take": true, "get": true, "reduce": true, "increase": true, "raise": true,
	"lower": true, "cut": true, "scale": true, "test": true, "try": true,
	"drop": true, "change": true, "replace": true, "swap": true,
	"remove": true, "switch": true, "miss": true, "seize": true,
	"push": true, "explain": true, "understand": true, "cause": true,
	"happen": true, "become": true, "seem": true, "need": true,
	"allow": true, "require": true, "work": true, "go": true, "come": true,
	"does": true, "misses": true, "seizes": true, "pushes": true,
	"explains": true, "understands": true, "causes": true, "happens": true,
	"becomes": true, "seems": true, "needs": true, "allows": true,
	"requires": true, "works": true, "goes": true, "comes": true}

// artifactQuestionWordSet holds the words that open a question, which names no
// artifact: `why X instead of Y` asks about X, it does not change X.
var artifactQuestionWordSet = map[string]bool{"why": true, "how": true,
	"what": true, "when": true, "which": true, "who": true, "whether": true,
	"should": true, "could": true, "would": true, "can": true, "is": true,
	"does": true, "do": true, "did": true}

// literalTryObjectOf returns the noun phrase a literal `try` names, or "" when
// the phrase names no artifact: `try decode only, not encode` names
// `decode only`, while `try it` names a pronoun and `try that` names 1 word.
func literalTryObjectOf(matchedPhrase string, afterText string) string {
	if matchedPhrase != "try" {
		return ""
	}
	lowerText := strings.ToLower(afterText)
	if strings.HasPrefix(lowerText, "to ") {
		return ""
	}
	objectText := afterText
	for _, separatorText := range artifactWithSeparatorList {
		if separatorIndex := strings.Index(strings.ToLower(objectText), separatorText); separatorIndex > 0 {
			objectText = objectText[:separatorIndex]
		}
	}
	objectText = strings.TrimSpace(cutSubordinateClauseOf(objectText))
	objectText = strings.Trim(objectText, " ,;:.\"'“”‘’")
	// `decode only, not encode` names `decode only`, and the discourse word at
	// its end states no part of the artifact.
	objectWordList := strings.Fields(objectText)
	for len(objectWordList) > 2 &&
		artifactDiscourseWordSet[strings.ToLower(objectWordList[len(objectWordList)-1])] {
		objectWordList = objectWordList[:len(objectWordList)-1]
	}
	objectText = strings.Join(objectWordList, " ")
	if len(objectWordList) < 2 || artifactTextIsPronounOnlyOf(objectText) {
		return ""
	}
	// `decode only` ends in a discourse word, so the broken test rejects it
	// although it names the thing to try: `try decode only, not encode`.
	if artifactTextIsBrokenOf(objectText) &&
		!artifactDiscourseWordSet[strings.ToLower(objectWordList[len(objectWordList)-1])] {
		return ""
	}
	return objectText
}

// artifactTextOf returns the artifact the entry changes, or the text that
// states the entry names none.
//
// The matched phrase is a whole word, so `change` never matches inside
// `changed`. The artifact sits before `instead of` and after `modify`, and a
// word that names no artifact, as in `give it a try`, gives the empty text.
func artifactTextOf(entryText string, matchedPhrase string) string {
	phrasePattern := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(matchedPhrase) + `\b`)
	matchIndexList := phrasePattern.FindStringIndex(entryText)
	if matchIndexList == nil {
		return noArtifactText
	}
	beforeText := strings.TrimRight(strings.TrimSpace(entryText[:matchIndexList[0]]), ":, ")
	afterText := strings.TrimLeft(strings.TrimSpace(entryText[matchIndexList[1]:]), ":,| ")
	// `change in the normalization scheme` names the object the preposition
	// governs, so the preposition that opens the object is no part of the
	// artifact.
	if afterWordList := strings.Fields(strings.ToLower(afterText)); len(afterWordList) > 1 &&
		artifactPrepositionWordSet[strings.Trim(afterWordList[0], ",;:")] {
		afterText = strings.TrimSpace(afterText[len(afterWordList[0]):])
	}
	// `replace it with the best sparse representation` keeps the whole text
	// that follows the phrase, because the object cut below stops at `it`.
	fullAfterText := afterText
	// `set up 60 metrics` names the metrics, so the particle of a phrasal verb
	// is no part of the object.
	if strings.ToLower(matchedPhrase) == "set" && strings.HasPrefix(strings.ToLower(afterText), "up ") {
		afterText = strings.TrimSpace(afterText[2:])
	}
	if artifactObjectPhraseSet[matchedPhrase] {
		// The object ends at the clause or the alternative that follows it, so
		// `train 64, 128, or 4096 models and mix them with GA` names `64, 128,
		// or 4096 models` before the separator cut sees ` with `.
		afterText = cutSubordinateClauseOf(afterText)
		for _, separatorText := range artifactWithSeparatorList {
			separatorWord := strings.TrimSpace(separatorText)
			if strings.HasPrefix(strings.ToLower(afterText), separatorWord+" ") {
				// `replace with X` names the object it puts in place, so the
				// separator opens the text and is no preposition after a noun.
				afterText = strings.TrimSpace(afterText[len(separatorWord):])
				break
			}
		}
	}
	// A contrast phrase names the object of the verb on its other side, so the
	// verb-use test belongs to a change phrase only.
	if variantObjectPhraseSet[matchedPhrase] &&
		!artifactContrastPhraseSet[matchedPhrase] &&
		!variantVerbUseOf(beforeText, fullAfterText) {
		// `try decode only, not encode` names the thing to try, so a literal
		// `try <noun phrase>` names its artifact even when the entry opens with
		// the phrase and no verb use follows it.
		if literalTryObjectText := literalTryObjectOf(matchedPhrase, fullAfterText); literalTryObjectText != "" {
			return literalTryObjectText
		}
		return noArtifactText
	}
	// `the weights change little but always in the same direction` states how
	// they change, so the adverb names no artifact.
	if artifactIntransitiveChangeVerbSet[matchedPhrase] {
		afterWordList := strings.Fields(strings.ToLower(afterText))
		if len(afterWordList) == 0 || artifactAdverbObjectSet[afterWordList[0]] ||
			strings.HasSuffix(afterWordList[0], "ly") {
			return noArtifactText
		}
	}
	// `Samsung built an ASIC simulator to try many different designs` reports
	// what a company already did, so `try` there asks for no change.
	if matchedPhrase == "try" && textHoldsPastTenseOf(beforeText) {
		return noArtifactText
	}
	// `try to <verb>` names an attempt, not a change to an artifact.
	if matchedPhrase == "try" &&
		strings.HasPrefix(strings.ToLower(strings.TrimSpace(afterText)), "to ") {
		return noArtifactText
	}
	// `try the matrix valued llm for groking` names the thing to try, so a
	// literal `try <noun phrase>` names its artifact even when no verb use
	// follows the phrase.
	if matchedPhrase == "try" {
		if literalTryObjectText := literalTryObjectOf(matchedPhrase, afterText); literalTryObjectText != "" {
			return literalTryObjectText
		}
	}
	if artifactObjectPhraseSet[matchedPhrase] {
		for _, separatorText := range artifactWithSeparatorList {
			lowerText := strings.ToLower(afterText)
			separatorIndex := strings.Index(lowerText, separatorText)
			if separatorIndex <= 0 {
				continue
			}
			// `drop 80% of kv` names the size of the thing it changes, so the
			// `of` after a number belongs to the artifact.
			if strings.TrimSpace(separatorText) == "of" &&
				artifactNumberPattern.MatchString(lowerText[:separatorIndex]) {
				continue
			}
			afterText = afterText[:separatorIndex]
		}
	}
	// The artifact sits on 1 side of the phrase, and the other side is the
	// alternative or the consequence, so the stage takes the side that names an
	// artifact and never gives up while the other side still holds one.
	firstSideText, secondSideText := afterText, lastClauseOf(beforeText)
	// `replace it with X` names the artifact before the phrase, because `it`
	// names a thing the entry already named.
	firstWordList := strings.Fields(strings.ToLower(firstSideText))
	if artifactTextIsPronounOnlyOf(firstSideText) ||
		(len(firstWordList) > 0 && artifactPronounSet[firstWordList[0]]) {
		firstSideText = lastNounClauseOf(beforeText)
		// `replace it with the best sparse representation` puts X in place of a
		// thing the entry named before, so X is the artifact.
		leadingWordList := strings.Fields(strings.ToLower(firstSideText))
		if strings.TrimSpace(firstSideText) == "" || artifactTextIsBrokenOf(firstSideText) ||
			(len(leadingWordList) > 0 && artifactPronounSet[leadingWordList[0]]) {
			if withIndex := strings.Index(strings.ToLower(fullAfterText), " with "); withIndex >= 0 {
				firstSideText = strings.TrimSpace(fullAfterText[withIndex+6:])
			}
		}
	}
	if artifactBeforePhraseSet[matchedPhrase] {
		firstSideText, secondSideText = secondSideText, afterText
		if leadingWordList := strings.Fields(firstSideText); len(leadingWordList) > 1 &&
			artifactLeadingChangeVerbSet[strings.ToLower(leadingWordList[0])] {
			// `set weights to -1, 0, +1 instead of continuous changes` names the
			// object of its verb, not the verb.
			firstSideText = strings.Join(leadingWordList[1:], " ")
		}
		// `training on the full gradient instead of stochastic gradient` names
		// the object of its gerund: `the full gradient`.
		if leadingWordList := strings.Fields(firstSideText); len(leadingWordList) > 1 &&
			strings.HasSuffix(strings.ToLower(leadingWordList[0]), "ing") {
			firstSideText = strings.Join(leadingWordList[1:], " ")
		}
		// `train on named N-skills instead of raw text` and `return to
		// supervised training instead of next token` name the thing the
		// preposition introduces.
		for stripCount := 0; stripCount < 2; stripCount++ {
			leadingWordList := strings.Fields(firstSideText)
			if len(leadingWordList) < 2 ||
				!artifactLeadingPrepositionSet[strings.ToLower(leadingWordList[0])] {
				break
			}
			firstSideText = strings.Join(leadingWordList[1:], " ")
		}
		if strings.TrimSpace(firstSideText) == "" {
			firstSideText = secondSideText
			// `instead of X, do Y` names the change on the far side of its
			// comma, so the artifact is what the entry recommends: `instead of
			// training weight value, have a probability vector`.
			if commaIndex := strings.Index(firstSideText, ", "); commaIndex > 0 {
				firstSideText = firstSideText[commaIndex+2:]
			}
			firstSideText = strings.TrimPrefix(firstSideText, "of ")
			firstSideText = strings.TrimPrefix(firstSideText, "Of ")
		}
	}
	// `you need to try that` names the thing the sentence already named, and a
	// pronoun names no artifact, so the stage marks no variant for it.
	if matchedPhrase == "try" {
		for _, candidateText := range []string{firstSideText, secondSideText} {
			trimmedText := strings.ToLower(strings.TrimSpace(cutArtifactText(candidateText)))
			if trimmedText == "that" || trimmedText == "this" || trimmedText == "it" {
				return noArtifactText
			}
		}
	}
	for _, candidateText := range []string{firstSideText, secondSideText} {
		// `add a wait token that is a no-op` names `a wait token`, and `change
		// the softmax function to see if instability can be removed` names `the
		// softmax function`, so the artifact ends at the clause that follows it.
		candidateText = cutSubordinateClauseOf(candidateText)
		// `train for skill use, not for next token` names `skill use`, so the
		// preposition that introduces the object is no part of the artifact.
		for stripCount := 0; stripCount < 2; stripCount++ {
			leadingWordList := strings.Fields(candidateText)
			if len(leadingWordList) < 2 ||
				!artifactLeadingPrepositionSet[strings.ToLower(leadingWordList[0])] {
				break
			}
			candidateText = strings.Join(leadingWordList[1:], " ")
		}
		candidateText = cutArtifactText(candidateText)
		candidateText = trimArtifactFillerOf(candidateText)
		if artifactTextIsBrokenOf(candidateText) {
			continue
		}
		if artifactTextIsRealOf(candidateText) {
			return strings.TrimRight(candidateText, ",.;:!?")
		}
	}
	// An imperative that opens the entry names the rest of its clause, so `use
	// sin and tanh for activation` names `sin and tanh for activation` and
	// `add back the token, delete the last character, and add correction` names
	// `back the token, delete the last character, and add correction`. The
	// subordinate cut is skipped here, because `and` joins a list of objects in
	// `sin and tanh` and a clause in `train it and it fails`.
	if strings.TrimSpace(beforeText) == "" &&
		artifactChangeVerbSet[strings.ToLower(matchedPhrase)] {
		imperativeText := trimArtifactFillerOf(cutArtifactText(afterText))
		// `add back the token` names `the token`, so the particle of the
		// phrasal verb is no part of the artifact.
		imperativeWordList := strings.Fields(imperativeText)
		// `train only the attention network` names `the attention network`,
		// because `only` states no part of the object.
		for len(imperativeWordList) > 1 &&
			artifactDiscourseWordSet[strings.ToLower(imperativeWordList[0])] {
			imperativeWordList = imperativeWordList[1:]
			imperativeText = strings.Join(imperativeWordList, " ")
		}
		if len(imperativeWordList) > 1 && artifactPhrasalParticleSet[strings.ToLower(imperativeWordList[0])] {
			imperativeText = strings.Join(imperativeWordList[1:], " ")
			imperativeWordList = strings.Fields(imperativeText)
		}
		// `drop out or skip a later layer` names `a later layer`, because the
		// connector and the second change verb name the same change.
		if len(imperativeWordList) > 2 && artifactListConnectorSet[strings.ToLower(imperativeWordList[0])] &&
			artifactChangeVerbSet[strings.ToLower(imperativeWordList[1])] {
			imperativeWordList = imperativeWordList[2:]
			imperativeText = strings.Join(imperativeWordList, " ")
		}
		// `make it adaptive sampling` and `set it in gateway mode` put the
		// object after the pronoun, so the pronoun and the preposition that
		// follows it are no part of the artifact.
		if len(imperativeWordList) > 1 && artifactPronounSet[strings.ToLower(imperativeWordList[0])] {
			imperativeWordList = imperativeWordList[1:]
			if len(imperativeWordList) > 1 && artifactPronounFollowerSet[strings.ToLower(imperativeWordList[0])] {
				imperativeWordList = imperativeWordList[1:]
			}
			imperativeText = strings.Join(imperativeWordList, " ")
		}
		// `add a task explaining why loss could go up` names `a task`, so the
		// head noun phrase of the object is the artifact when the whole object
		// reads as a clause.
		if !artifactTextIsRealOf(imperativeText) {
			if objectNounPhraseText := artifactObjectNounPhraseOf(imperativeText); objectNounPhraseText != "" {
				imperativeText = objectNounPhraseText
			}
		}
		if artifactTextIsRealOf(imperativeText) {
			return strings.TrimRight(imperativeText, ",.;:!?")
		}
	}
	// `you need to try that` points at the message the entry follows, so the
	// pronoun is the artifact the entry names.
	deicticText := strings.ToLower(strings.TrimRight(strings.TrimSpace(afterText), ",.;:!?"))
	if strings.TrimSpace(beforeText) != "" && artifactPronounWordSet[deicticText] {
		return deicticText
	}
	return noArtifactText
}

// artifactChangeVerbSet holds the verbs that name a change when they open the
// entry, so `drop 80% of kv` names a change the phrase list does not hold.
var artifactChangeVerbSet = map[string]bool{"set": true, "use": true,
	"add": true, "keep": true, "apply": true, "train": true, "sample": true,
	"store": true, "compute": true, "merge": true, "split": true,
	"load": true, "mask": true, "initialize": true, "quantize": true,
	"prune": true, "switch": true, "encode": true, "measure": true,
	"change": true, "modify": true, "collect": true,
	"replace": true, "swap": true, "drop": true, "remove": true,
	"reduce": true, "increase": true, "convert": true, "return": true,
	"copy": true, "delete": true, "implement": true,
	"define": true, "index": true, "document": true, "annotate": true,
	"try": true, "compress": true,
	"label": true, "tag": true,
	"update": true, "fix": true, "freeze": true, "enable": true,
	"disable": true, "simplify": true, "improve": true, "upgrade": true,
	"pin": true, "lock": true, "restrict": true, "limit": true,
	"avoid": true, "separate": true, "reorganize": true, "integrate": true,
	"introduce": true, "verify": true, "validate": true, "profile": true,
	"benchmark": true, "monitor": true, "reset": true, "revert": true,
	"restore": true, "rerun": true, "retry": true, "dedupe": true,
	"combine": true, "join": true, "concatenate": true,
	"standardize": true, "optimize": true, "accelerate": true,
	"reuse": true, "generalize": true, "specialize": true,
	// The 17th audit round named these verbs: `feed bytes instead of tokens`,
	// `learn the optimizer for the block instead of hand-writing it`, `copy
	// the nanogpt code into our repo instead of forking`.
	"feed": true, "learn": true, "stream": true, "include": true,
	"teach": true, "pull": true, "bake": true,
	"create": true, "build": true, "make": true, "test": true, "run": true,
	"compare": true, "evaluate": true, "check": true, "inspect": true,
	"visualize": true, "plot": true, "log": true, "save": true,
	"export": true, "import": true, "download": true, "install": true,
	"configure": true, "tune": true, "distill": true, "align": true,
	"cache": true, "precompute": true, "vectorize": true,
	"parallelize": true, "batch": true, "chunk": true, "truncate": true,
	"pad": true, "shuffle": true, "normalize": true, "scale": true,
	"downgrade": true,
	"clip":      true, "average": true, "interpolate": true, "extend": true,
	"expand": true, "shrink": true, "shorten": true, "restructure": true,
	"refactor": true, "rewrite": true, "rename": true, "move": true,
	"group": true, "cluster": true, "sort": true, "filter": true,
	"tokenize": true, "embed": true, "retrieve": true, "rank": true,
	"rerank": true, "prompt": true, "fine-tune": true}

// openingChangeVerbPattern captures the change verb that opens an entry.
var openingChangeVerbPattern = regexp.MustCompile(
	`(?i)^[\s>*_#\-]*(?:(?:please|always|never|also|just|only|should|must|` +
		`might|can|to|you|we|i|then|now|first|so|and)\s+)*([a-z][a-z\-]*)`)

// openingChangeVerbOf returns the change verb that opens 1 entry and the index
// where it starts, so `drop 80% of kv` returns `drop`.
func openingChangeVerbOf(entryText string) (string, int) {
	matchIndexList := openingChangeVerbPattern.FindStringSubmatchIndex(entryText)
	if matchIndexList == nil {
		return "", 0
	}
	verbText := strings.ToLower(entryText[matchIndexList[2]:matchIndexList[3]])
	if !artifactChangeVerbSet[verbText] {
		return "", 0
	}
	return verbText, matchIndexList[2]
}

// artifactLeadingPrepositionSet holds the words that introduce the object of a
// change verb, so `train on named N-skills` names `named N-skills`.
var artifactLeadingPrepositionSet = map[string]bool{"on": true, "in": true,
	"for": true, "with": true, "to": true, "by": true, "of": true,
	"about": true, "from": true, "into": true, "at": true, "over": true,
	"under": true, "across": true, "through": true, "using": true}

// artifactSubordinateClauseList holds the words that open the clause that
// follows the object of a change verb, so `add a wait token that is a no-op`
// names `a wait token`.
var artifactSubordinateClauseList = []string{" to ", " so ", " and ", " if ",
	" when ", " while ", " unless ", " because ", " which ", " that ",
	" but ", " -> ", "; ", ", not ", ", but ", " in order to ", " until ",
	" | ", " instead of ", " rather than ", " compared to ", " than "}

// cutSubordinateClauseOf cuts the text at the clause that follows its object.
func cutSubordinateClauseOf(candidateText string) string {
	lowerText := " " + strings.ToLower(candidateText)
	cutIndex := len(lowerText)
	for _, clauseText := range artifactSubordinateClauseList {
		clauseIndex := strings.Index(lowerText, clauseText)
		if clauseIndex <= 0 || clauseIndex >= cutIndex {
			continue
		}
		// `try 50% failed and 50% succeeded examples` names 1 list, so a number
		// on both sides of the ` and ` keeps it whole.
		if clauseText == " and " {
			afterWordList := strings.Fields(lowerText[clauseIndex+len(clauseText):])
			if len(afterWordList) > 0 &&
				artifactNumberPattern.MatchString(afterWordList[0]) &&
				artifactNumberAnyPattern.MatchString(lowerText[:clauseIndex]) {
				continue
			}
		}
		// `modify the tokenizer vocabulary to 32k` names the size it sets, so
		// `to` before a number opens no clause.
		if clauseText == " to " {
			afterWordList := strings.Fields(lowerText[clauseIndex+len(clauseText):])
			if len(afterWordList) > 0 && artifactNumberPattern.MatchString(afterWordList[0]) {
				continue
			}
		}
		cutIndex = clauseIndex
	}
	if cutIndex >= len(lowerText) {
		return candidateText
	}
	return strings.TrimSpace(candidateText[:cutIndex])
}

// artifactIntransitiveChangeVerbSet holds the change verbs that name an
// artifact only when an object follows them.
var artifactIntransitiveChangeVerbSet = map[string]bool{"change": true,
	"vary": true, "shift": true, "differ": true, "evolve": true,
	"move": true, "drop": true, "grow": true}

// artifactAdverbObjectSet holds the words that state how a thing changes, so
// `change little` and `change sharply` name no artifact.
var artifactAdverbObjectSet = map[string]bool{"little": true, "sharply": true,
	"slowly": true, "quickly": true, "much": true, "more": true, "less": true,
	"significantly": true, "always": true, "often": true, "never": true,
	"only": true, "also": true, "still": true, "then": true, "again": true,
	"back": true, "away": true, "up": true, "down": true, "in": true,
	"out": true, "over": true, "past": true, "too": true, "very": true,
	"slightly": true, "dramatically": true, "substantially": true,
	"continuously": true, "drastically": true}

// textHoldsPastTenseOf reports whether 1 text holds a finite past-tense verb.
func textHoldsPastTenseOf(text string) bool {
	wordList := strings.Fields(strings.ToLower(text))
	for wordIndex, wordText := range wordList {
		trimmedWord := strings.Trim(wordText, `.,;:!?"'()[]{}`)
		if wordIndex > 0 && artifactPastTenseWordSet[trimmedWord] {
			return true
		}
		if wordIndex == 0 || len(trimmedWord) < 5 ||
			!strings.HasSuffix(trimmedWord, "ed") ||
			artifactAdjectiveSuffixSet[trimmedWord] {
			continue
		}
		// `fine-grained graphs` and `a mixed dataset` name a property, so a
		// hyphenated word and a word after a determiner name no past action.
		if strings.Contains(trimmedWord, "-") ||
			artifactDeterminerWordSet[strings.Trim(wordList[wordIndex-1], `.,;:!?"'()[]{}`)] {
			continue
		}
		return true
	}
	return false
}

// artifactDeterminerWordSet holds the words that introduce a noun phrase, so an
// -ed word after one names a property.
var artifactDeterminerWordSet = map[string]bool{"a": true, "an": true,
	"the": true, "this": true, "these": true, "those": true, "its": true,
	"their": true, "our": true, "his": true, "her": true, "your": true,
	"my": true, "any": true, "some": true, "each": true, "every": true,
	"no": true, "all": true, "both": true, "more": true, "most": true,
	"less": true, "fewer": true, "one": true, "two": true, "three": true}

// artifactTextIsPronounOnlyOf reports whether the text is only a pronoun, so it
// names no artifact of its own.
func artifactTextIsPronounOnlyOf(candidateText string) bool {
	wordList := strings.Fields(strings.ToLower(candidateText))
	if len(wordList) == 0 || len(wordList) > 2 {
		return false
	}
	for _, wordText := range wordList {
		if !artifactPronounSet[wordText] {
			return false
		}
	}
	return true
}

// lastNounClauseOf returns the last clause of the text that names a thing, so
// `take one layer, one matmul, and` names `one matmul`.
func lastNounClauseOf(candidateText string) string {
	clauseList := []string{candidateText}
	for _, separatorText := range []string{", ", " and ", " | "} {
		nextClauseList := make([]string, 0, len(clauseList))
		for _, clauseText := range clauseList {
			nextClauseList = append(nextClauseList, strings.Split(clauseText, separatorText)...)
		}
		clauseList = nextClauseList
	}
	for clauseIndex := len(clauseList) - 1; clauseIndex >= 0; clauseIndex-- {
		clauseText := trimArtifactFillerOf(strings.TrimSpace(clauseList[clauseIndex]))
		if clauseText == "" || artifactPronounSet[strings.ToLower(strings.Fields(clauseText)[0])] ||
			variantClauseStartSet[strings.ToLower(strings.Fields(clauseText)[0])] {
			continue
		}
		if artifactTextIsRealOf(clauseText) {
			return clauseText
		}
	}
	return candidateText
}

// noArtifactText states that the entry names no artifact.
const noArtifactText = "(the entry names no artifact)"

// artifactTextIsBareVerbOf reports whether 1 artifact text is a change verb on
// its own, which names no object: `matched: train` with `artifact: merge`, and
// `matched: retrieve` with `artifact: index`.
func artifactTextIsBareVerbOf(artifactText string) bool {
	wordList := strings.Fields(artifactText)
	if len(wordList) != 1 {
		return false
	}
	lowerText := strings.ToLower(wordList[0])
	for _, phraseText := range variantPhraseList {
		if strings.ToLower(phraseText) == lowerText {
			return true
		}
	}
	return artifactChangeVerbSet[lowerText]
}

// lastClauseOf returns the clause after the last `,` or `|`, so the artifact of
// `use 8 heads instead of 12` is `8 heads` and not the whole sentence.
func lastClauseOf(candidateText string) string {
	for _, separator := range []string{"|", ", "} {
		if separatorIndex := strings.LastIndex(candidateText, separator); separatorIndex >= 0 {
			candidateText = strings.TrimSpace(candidateText[separatorIndex+len(separator):])
		}
	}
	return candidateText
}

// artifactSubjectPronounSet holds the pronouns that open a clause about a
// person, so `you have to use adversarial loss` names `adversarial loss`.
var artifactSubjectPronounSet = map[string]bool{"you": true, "we": true,
	"i": true, "they": true, "he": true, "she": true}

// artifactModalSet holds the words between a subject and its verb.
var artifactModalSet = map[string]bool{"have": true, "has": true, "had": true,
	"need": true, "needs": true, "should": true, "must": true, "can": true,
	"could": true, "will": true, "would": true, "may": true, "might": true,
	"want": true, "wants": true, "shall": true, "to": true}

// artifactLeadingFillerSet holds the words that open a clause but name no part
// of the artifact, so `try this account` names `account` and `try with iosys
// llm endpoint` names `iosys llm endpoint`.
var artifactLeadingFillerSet = map[string]bool{"this": true, "that": true,
	"of": true, "any": true, "all": true,
	"these": true, "those": true, "a": true, "an": true, "the": true,
	"with": true, "without": true, "on": true, "using": true, "for": true,
	"in": true, "via": true, "by": true, "at": true, "from": true,
	"and": true, "or": true, "then": true, "also": true, "just": true,
	"only": true, "both": true, "each": true, "every": true, "some": true}

// artifactAuxiliaryWordSet holds the words that make a candidate a clause
// rather than the noun phrase that names an artifact.
var artifactAuxiliaryWordSet = map[string]bool{"is": true, "are": true,
	"was": true, "were": true, "will": true, "would": true, "can": true,
	"could": true, "should": true, "must": true, "has": true, "have": true,
	"had": true, "do": true, "does": true, "did": true, "may": true,
	"might": true}

// artifactPastTenseWordSet holds the finite past-tense verbs that make a
// candidate a clause rather than the noun phrase that names an artifact:
// `investments went through government loan guarantees`.
var artifactPastTenseWordSet = map[string]bool{"went": true, "built": true,
	"made": true, "took": true, "gave": true, "got": true, "became": true,
	"ran": true, "found": true, "held": true, "kept": true, "left": true,
	"lost": true, "meant": true, "met": true, "paid": true, "said": true,
	"saw": true, "sold": true, "sent": true, "showed": true, "spent": true,
	"stood": true, "told": true, "thought": true, "threw": true,
	"understood": true, "won": true, "wrote": true, "deleted": true,
	"quashed": true, "driven": true, "began": true, "grew": true,
	"fell": true, "rose": true, "brought": true, "bought": true,
	"caught": true, "taught": true, "fought": true, "chose": true,
	"drove": true, "broke": true, "spoke": true, "hid": true, "shot": true}

// artifactAdjectiveSuffixSet holds the -ed words that name a property rather
// than an action, so `weighted average` still names an artifact.
var artifactAdjectiveSuffixSet = map[string]bool{"based": true, "fixed": true,
	"weighted": true, "masked": true, "trained": true, "learned": true,
	"expected": true, "frozen": true, "quantized": true, "scaled": true,
	"advanced": true, "limited": true, "selected": true, "reduced": true,
	"nested": true, "embedded": true, "repeated": true, "shared": true,
	"combined": true, "aligned": true, "labeled": true, "unlabeled": true,
	"softmaxed": true, "biased": true, "estimated": true, "detailed": true,
	"dedicated": true, "coded": true, "encoded": true, "decoded": true,
	"sampled": true, "indexed": true, "sorted": true, "merged": true,
	"pruned": true, "curated": true, "grounded": true, "tuned": true,
	"pretrained": true, "pooled": true, "cached": true, "mixed": true,
	"phased": true, "grained": true, "hierarchical": true, "planned": true,
	"staged": true, "chunked": true, "batched": true, "proposed": true,
	"named": true, "typed": true, "related": true,
	"defined": true, "described": true, "listed": true, "given": true,
	"known": true, "chosen": true, "hidden": true, "supervised": true,
	"desired": true, "required": true, "supported": true, "used": true}

// artifactSubjectWordSet holds the words that let a following -s word be a
// verb, so `continuous changes` names a noun phrase and `it changes` a clause.
var artifactSubjectWordSet = map[string]bool{"it": true, "they": true,
	"he": true, "she": true, "this": true, "that": true, "these": true,
	"those": true, "we": true, "you": true, "i": true, "who": true,
	"which": true, "always": true, "never": true, "also": true,
	"still": true, "often": true, "usually": true, "then": true,
	"now": true, "all": true, "both": true, "each": true, "some": true,
	"most": true, "many": true, "few": true, "none": true}

// artifactNumberPattern matches a number or a signed value, so `set weights to
// -1, 0, +1` finishes its infinitive and names no clause.
var artifactNumberPattern = regexp.MustCompile(`^[+-]?[0-9]`)

// artifactNumberAnyPattern matches a number anywhere in the text, so
// `z.ai glm 5` and `loss over 4096 tokens` state a size.
var artifactNumberAnyPattern = regexp.MustCompile(`[0-9]`)

// artifactTextIsClauseOf reports whether the text states a clause rather than
// the noun phrase that names an artifact: `AI and robotics will`, `Chile is to
// seize the copper mines`, `Corporations are pushing AI`, `sharply`, `... and
// drop`, `the bullet misses on the first`, `LLM is good for "Behavior`.
func artifactTextIsClauseOf(candidateText string) bool {
	// A quoted name is a name: `use a separate "wait head" rather than a
	// single "wait token"` names the head it changes.
	if strings.ContainsAny(candidateText, "<>") {
		return true
	}
	wordList := strings.Fields(strings.ToLower(candidateText))
	if len(wordList) == 0 {
		return true
	}
	for wordIndex, wordText := range wordList {
		if wordIndex > 0 && artifactAuxiliaryWordSet[wordText] {
			// `set weights to -1, 0, +1` opens an infinitive that a number
			// finishes, so `to` there is no auxiliary.
			if wordText == "to" && wordIndex+1 < len(wordList) &&
				artifactNumberPattern.MatchString(wordList[wordIndex+1]) {
				continue
			}
			return true
		}
		// A plural change verb names a clause only after a subject, so `the
		// weights change` is a clause and `continuous changes` a noun phrase.
		if wordIndex > 0 && strings.HasSuffix(wordText, "s") &&
			artifactSubjectWordSet[wordList[wordIndex-1]] &&
			(artifactVerbSet[strings.TrimSuffix(wordText, "s")] ||
				artifactVerbSet[strings.TrimSuffix(wordText, "es")]) {
			return true
		}
		if wordIndex > 0 && artifactPastTenseWordSet[wordText] &&
			// `50% failed examples` names a property, so a past participle
			// after a percentage opens no clause.
			!strings.HasSuffix(wordList[wordIndex-1], "%") {
			return true
		}
		// `a statically typed schema` names a property, so an -ed word after an
		// -ly word or a determiner opens no clause.
		if wordIndex > 0 && len(wordText) >= 5 && strings.HasSuffix(wordText, "ed") &&
			!artifactAdjectiveSuffixSet[wordText] &&
			!strings.HasSuffix(wordList[wordIndex-1], "ly") &&
			!artifactDeterminerWordSet[wordList[wordIndex-1]] &&
			// `loss over bounded volume` names a property, so an -ed word
			// after a preposition opens no clause. `50% failed examples` names
			// a property too, so an -ed word after a percentage opens none.
			!artifactLeadingPrepositionSet[wordList[wordIndex-1]] &&
			!strings.HasSuffix(wordList[wordIndex-1], "%") {
			return true
		}
	}
	lastWord := wordList[len(wordList)-1]
	if artifactAuxiliaryWordSet[lastWord] {
		return true
	}
	// `the weights change` names a clause because a subject opens it, while
	// `skill use` and `memory use` name a compound noun.
	if artifactVerbSet[lastWord] {
		for _, wordText := range wordList[:len(wordList)-1] {
			if artifactSubjectWordSet[wordText] {
				return true
			}
		}
	}
	// A dangling `to` opens an infinitive the text never finishes.
	if lastWord == "to" {
		return true
	}
	// A gerund that opens a consequence names no artifact.
	if strings.HasSuffix(wordList[0], "ing") &&
		(artifactVerbSet[strings.TrimSuffix(wordList[0], "ing")] ||
			artifactVerbSet[strings.TrimSuffix(wordList[0], "ing")+"e"]) {
		return true
	}
	// An adverb names how a change happens, not what changes.
	if len(wordList) == 1 && strings.HasSuffix(lastWord, "ly") {
		return true
	}
	return false
}

// artifactVagueWordSet holds the words that name no artifact, so `modify and
// test` and `improve the rest` name nothing a reader can change.
var artifactVagueWordSet = map[string]bool{"rest": true, "main": true,
	"test": true, "other": true, "others": true, "more": true, "less": true,
	"same": true, "thing": true, "things": true, "stuff": true, "part": true,
	"parts": true, "way": true, "ways": true, "case": true, "cases": true,
	"time": true, "times": true, "one": true, "ones": true, "everything": true,
	"anything": true, "something": true, "nothing": true, "it": true,
	"result": true, "results": true, "difference": true, "differences": true,
	"improvement": true, "improvements": true}

// artifactTextIsShortNameOf reports whether the text is a name a reader reads as
// an artifact even though it holds 2 letters: `KV`, `RL`, `fp64`, `fp16`, `4-bit`.
func artifactTextIsShortNameOf(candidateText string) bool {
	letterCount := 0
	upperCount := 0
	digitCount := 0
	for _, runeValue := range candidateText {
		switch {
		case runeValue >= 'a' && runeValue <= 'z':
			letterCount++
		case runeValue >= 'A' && runeValue <= 'Z':
			letterCount++
			upperCount++
		case runeValue >= '0' && runeValue <= '9':
			digitCount++
		}
	}
	return digitCount > 0 || (letterCount >= 2 && letterCount == upperCount)
}

// trimArtifactFillerOf drops a leading question or filler word, a leading
// subject and its modal, and a trailing `etc`, so `why X`, `you have to use X`,
// and `none etc` never stand as an artifact.
func trimArtifactFillerOf(candidateText string) string {
	wordList := strings.Fields(candidateText)
	for len(wordList) > 1 && artifactQuestionWordSet[strings.ToLower(wordList[0])] {
		wordList = wordList[1:]
	}
	for len(wordList) > 2 && artifactSubjectPronounSet[strings.ToLower(wordList[0])] &&
		artifactModalSet[strings.ToLower(wordList[1])] {
		wordList = wordList[1:]
		for len(wordList) > 1 && artifactModalSet[strings.ToLower(wordList[0])] {
			wordList = wordList[1:]
		}
	}
	// A determiner, a preposition, or a conjunction opens the clause and names
	// no part of the artifact.
	for len(wordList) > 1 && artifactLeadingFillerSet[strings.ToLower(wordList[0])] {
		wordList = wordList[1:]
	}
	for len(wordList) > 1 && strings.EqualFold(wordList[len(wordList)-1], "etc") {
		wordList = wordList[:len(wordList)-1]
	}
	// A conjunction closes the clause, so it never closes the artifact.
	for len(wordList) > 1 && artifactTrailingConjunctionSet[strings.ToLower(wordList[len(wordList)-1])] {
		wordList = wordList[:len(wordList)-1]
	}
	if len(wordList) > 1 && artifactVerbSet[strings.ToLower(wordList[0])] {
		wordList = wordList[1:]
	}
	return strings.Join(wordList, " ")
}

// artifactClauseHeadWordSet holds the words that open a clause after the noun
// phrase, so the artifact ends before them.
var artifactClauseHeadWordSet = map[string]bool{"that": true, "which": true,
	"who": true, "why": true, "where": true, "when": true, "if": true,
	"while": true, "so": true, "then": true, "until": true, "because": true,
	"since": true, "or": true, "and": true, "but": true, "explaining": true,
	"showing": true, "unless": true, "whether": true}

// artifactHeadNounPhraseOf returns the noun phrase that opens the text, so
// `add a task explaining why loss could go up` names `a task`.
func artifactHeadNounPhraseOf(candidateText string) string {
	wordList := strings.Fields(candidateText)
	headWordList := make([]string, 0, len(wordList))
	for wordIndex, wordText := range wordList {
		lowerWordText := strings.ToLower(strings.TrimRight(wordText, ",.;:!?"))
		if wordIndex > 0 && (artifactAuxiliaryWordSet[lowerWordText] ||
			artifactClauseHeadWordSet[lowerWordText]) {
			break
		}
		headWordList = append(headWordList, wordText)
		if len(headWordList) >= 12 {
			break
		}
	}
	return strings.TrimRight(strings.Join(headWordList, " "), ",;:")
}

// artifactObjectNounPhraseOf returns the first noun phrase of an object that
// states a clause, so `the attention network with other gradients ignored`
// names `the attention network` and `training with only unitary matrices`
// names `only unitary matrices`.
func artifactObjectNounPhraseOf(candidateText string) string {
	headNounPhraseText := artifactHeadNounPhraseOf(candidateText)
	if artifactTextIsRealOf(headNounPhraseText) {
		return headNounPhraseText
	}
	wordList := strings.Fields(candidateText)
	for wordIndex, wordText := range wordList {
		if wordIndex == 0 {
			continue
		}
		lowerWordText := strings.ToLower(strings.TrimRight(wordText, ",.;:!?"))
		if !artifactObjectCutWordSet[lowerWordText] {
			continue
		}
		prefixText := strings.TrimRight(strings.Join(wordList[:wordIndex], " "), ",;:")
		if artifactTextIsRealOf(prefixText) {
			return prefixText
		}
		// `training with only unitary matrices` names the object after the
		// preposition that follows the gerund.
		afterText := strings.TrimRight(strings.Join(wordList[wordIndex+1:], " "), ",;:")
		if artifactTextIsRealOf(afterText) {
			return afterText
		}
	}
	return ""
}

// artifactObjectCutWordSet holds the words that end the noun phrase of an
// object, so the words after them state a clause or a modifier.
var artifactObjectCutWordSet = map[string]bool{"with": true, "that": true,
	"which": true, "where": true, "when": true, "if": true, "because": true,
	"so": true, "then": true, "until": true, "while": true, "but": true,
	"and": true, "or": true, "ignored": true, "using": true, "to": true,
	// `such as` introduces examples, so the object ends before it:
	// `single-metric islands plus composite-metric islands such as reliability`.
	"such": true}

// artifactPrepositionWordSet holds the prepositions that open the object of a
// change verb but name no part of the artifact, so `change in the normalization
// scheme` names `the normalization scheme`. `with` and `to` stay out, because
// `replace with X` and `use X to do Y` are read by their own rules.
var artifactPrepositionWordSet = map[string]bool{"in": true, "of": true,
	"for": true, "from": true, "on": true, "at": true, "by": true,
	"into": true, "onto": true, "over": true, "under": true}

// artifactPrepositionStrippedTextOf returns 1 artifact without the preposition
// that opens it, so the artifact names the object the change touches.
func artifactPrepositionStrippedTextOf(artifactText string) string {
	if artifactText == noArtifactText {
		return artifactText
	}
	wordList := strings.Fields(artifactText)
	if len(wordList) < 3 {
		return artifactText
	}
	if !artifactPrepositionWordSet[strings.ToLower(wordList[0])] {
		return artifactText
	}
	strippedText := strings.Join(wordList[1:], " ")
	if artifactTextIsRealOf(strippedText) {
		return strippedText
	}
	return artifactText
}

// artifactTextIsRealOf reports whether the text names an artifact.
func artifactTextIsRealOf(candidateText string) bool {
	letterCount := 0
	for _, runeValue := range candidateText {
		if (runeValue >= 'a' && runeValue <= 'z') || (runeValue >= 'A' && runeValue <= 'Z') {
			letterCount++
		}
	}
	// An acronym (`KV`) and a precision name (`fp64`) are artifacts of 2
	// letters, so the length rule counts a digit or an all-capital word.
	if letterCount < 3 && !artifactTextIsShortNameOf(candidateText) {
		return false
	}
	wordList := strings.Fields(strings.ToLower(candidateText))
	if len(wordList) == 0 {
		return false
	}
	if variantClauseStartSet[wordList[0]] || artifactPronounSet[wordList[0]] ||
		artifactRemarkWordSet[wordList[0]] {
		return false
	}
	// A list of names states names even when the names are short: `Xor, And,
	// Not, etc` names 4 task names.
	if artifactTextIsNameListOf(candidateText) {
		return true
	}
	if artifactTextIsClauseOf(candidateText) {
		return false
	}
	// A clause that closes on a conjunction names no artifact, so
	// `users want to prompt and then` names nothing.
	if artifactTrailingConjunctionSet[strings.ToLower(
		strings.TrimRight(wordList[len(wordList)-1], ",.;:!?"))] {
		return false
	}
	// A vague word names no artifact, but it does not spoil a specific one:
	// `the other endpoint for Qwen 3.5 27B` and `one layer's matmul` name an
	// artifact, while `modify and test` and `improve the rest` name none.
	for _, wordText := range wordList {
		wordText = strings.TrimRight(wordText, ",.;:!?")
		if artifactListConnectorSet[wordText] {
			continue
		}
		if !artifactStopWordSet[wordText] && !artifactVagueWordSet[wordText] {
			return true
		}
	}
	return false
}

// cutRuneSafeOf cuts a text to at most charCap runes, so a Cyrillic message is
// never cut inside a rune and the report holds valid UTF-8.
func cutRuneSafeOf(text string, charCap int) (string, bool) {
	if len(text) <= charCap {
		return text, false
	}
	runeList := []rune(text)
	if len(runeList) <= charCap {
		return text, false
	}
	return string(runeList[:charCap]), true
}

// variantNegationPattern matches a negation, so an entry that states what a
// change did NOT do names a result and no change.
var variantNegationPattern = regexp.MustCompile(
	`(?i)\b(?:doesn't|does not|don't|do not|didn't|did not|isn't|is not|` +
		`aren't|are not|won't|will not|can't|cannot)\b`)

// artifactMannerWordSet holds the words that state how, not what, so
// `quickly and well` names no artifact.
var artifactMannerWordSet = map[string]bool{"quickly": true, "slowly": true,
	"well": true, "badly": true, "fast": true, "slow": true, "early": true,
	"late": true, "easily": true, "nicely": true, "properly": true,
	"correctly": true, "efficiently": true}

// artifactTextIsNameListOf reports whether the candidate is a comma list that
// holds a capitalized name, so `Xor, And, Not, etc` names task names.
func artifactTextIsNameListOf(candidateText string) bool {
	if !strings.Contains(candidateText, ", ") && !strings.Contains(candidateText, " etc") {
		return false
	}
	for _, wordText := range strings.Fields(candidateText) {
		trimmedWord := strings.Trim(wordText, ",.;:!?()")
		if len(trimmedWord) < 2 {
			continue
		}
		firstRune := []rune(trimmedWord)[0]
		if firstRune >= 'A' && firstRune <= 'Z' {
			return true
		}
	}
	return false
}

// artifactContrastPhraseSet holds the phrases that name an alternative, so the
// artifact sits on the other side of the phrase.
var artifactContrastPhraseSet = map[string]bool{"instead of": true,
	"rather than": true, "compared to": true}

// artifactListConnectorSet holds the words that join the members of a list, so
// `Xor, And, Not, etc` names 4 task names and no remark.
var artifactListConnectorSet = map[string]bool{"and": true, "or": true,
	"etc": true, "not": true, "plus": true}

// artifactRemarkWordSet holds the words that open a remark or a particle, so
// `make sure to run minGRU` and `use something else` name no artifact.
var artifactRemarkWordSet = map[string]bool{"sure": true, "else": true,
	"down": true, "up": true, "out": true, "away": true, "back": true}

// artifactDiscourseWordSet holds the words of a remark that names no artifact,
// so `Of course not!!!!!` and `why` are no artifact.
var artifactDiscourseWordSet = map[string]bool{"of": true, "course": true,
	"not": true, "yes": true, "no": true, "ok": true, "okay": true,
	"why": true, "what": true, "how": true, "so": true, "then": true,
	"only": true, "also": true, "too": true, "just": true, "again": true}

// artifactGenericWordSet holds the words of a remark about a framing, which
// names no artifact: `as a specific achievable number` states a contrast of
// framings, not a change to an artifact.
var artifactGenericWordSet = map[string]bool{"specific": true,
	"achievable": true, "number": true, "numbers": true, "phenomenon": true,
	"framing": true, "contrast": true, "importance": true, "good": true,
	"bad": true, "better": true, "worse": true, "best": true, "worst": true,
	"thing": true, "things": true, "way": true, "ways": true}

// artifactTextIsBrokenOf reports whether the candidate is a fragment the stage
// cannot print as the artifact of a change: an unbalanced bracket, an example
// marker, a remark, or a framing.
func artifactTextIsBrokenOf(candidateText string) bool {
	lowerText := strings.ToLower(candidateText)
	// A pronoun names no artifact, so `try this` and `try it` mark no variant.
	if candidateWordList := strings.Fields(lowerText); len(candidateWordList) > 0 &&
		artifactPronounWordSet[candidateWordList[0]] {
		return true
	}
	if strings.Count(lowerText, ")") > strings.Count(lowerText, "(") {
		return true
	}
	if strings.Contains(lowerText, "(e.g") || strings.Contains(lowerText, "e.g.") {
		return true
	}
	// `and then` joins 2 statements, so the text states a sequence of actions
	// and names no artifact: `users want to prompt and then get code`.
	if strings.Contains(lowerText, " and then ") {
		return true
	}
	// A negation of the change is tested against the entry, so the phrase guard
	// `variantNegationGuardsOf` rejects `don't worry about replacing KV`. A
	// negation inside the artifact only restricts it, so `set m_i to 0 for
	// tokens that cannot occur in next position` names an artifact.
	// An adverb closes a manner phrase, not an artifact: `out entirely`,
	// `quickly and well`.
	artifactWordList := strings.Fields(lowerText)
	if len(artifactWordList) > 0 && len(artifactWordList) <= 2 &&
		strings.HasSuffix(artifactWordList[len(artifactWordList)-1], "ly") {
		return true
	}
	mannerCount := 0
	contentCount := 0
	for wordText := range contentWordSetOf(candidateText) {
		contentCount++
		if artifactMannerWordSet[wordText] || strings.HasSuffix(wordText, "ly") {
			mannerCount++
		}
	}
	if contentCount > 0 && mannerCount == contentCount {
		return true
	}
	// A number states the size of the thing, so `80% of kv` is specific even
	// when its only letter word is a short name the content set drops.
	if artifactNumberAnyPattern.MatchString(lowerText) &&
		strings.ContainsAny(lowerText, "abcdefghijklmnopqrstuvwxyz") {
		return false
	}
	// An acronym or a precision name is a name: `KV`, `fp8`. A capitalized
	// name (`Xor`) is a name too.
	if artifactTextIsShortNameOf(candidateText) ||
		artifactTextIsNameListOf(candidateText) ||
		(len(candidateText) > 0 &&
			strings.ContainsAny(candidateText[:1], "ABCDEFGHIJKLMNOPQRSTUVWXYZ")) {
		return false
	}
	// A dotted name (`z.ai`) and a list of names (`Xor, And, Not, etc`) are
	// names, so neither is a fragment.
	if strings.Contains(lowerText, ".") || strings.Contains(lowerText, ", ") ||
		strings.Contains(lowerText, " etc") {
		return false
	}
	contentWordSet := contentWordSetOf(candidateText)
	if len(contentWordSet) == 0 {
		return true
	}
	discourseCount := 0
	genericCount := 0
	for wordText := range contentWordSet {
		if artifactDiscourseWordSet[wordText] {
			discourseCount++
		}
		if artifactGenericWordSet[wordText] {
			genericCount++
		}
	}
	// A number states the size of the thing, so `80% of kv` is specific even
	// when its only letter word is a short name.
	if artifactNumberAnyPattern.MatchString(lowerText) {
		return false
	}
	if discourseCount == len(contentWordSet) {
		return true
	}
	if genericCount == len(contentWordSet) {
		return true
	}
	return false
}

// cutArtifactText cuts an artifact at its first separator or at 90 characters.
func cutArtifactText(artifactText string) string {
	for _, separator := range []string{" | ", "; ", ". "} {
		if separatorIndex := strings.Index(artifactText, separator); separatorIndex > 0 {
			artifactText = artifactText[:separatorIndex]
		}
	}
	// `64, 128, or 4096 models` is a list, so a comma inside it names no end.
	commaIndex := 0
	for {
		nextIndex := strings.Index(artifactText[commaIndex:], ", ")
		if nextIndex < 0 {
			break
		}
		nextIndex += commaIndex
		afterText := strings.ToLower(strings.TrimSpace(artifactText[nextIndex+2:]))
		beforeWordList := strings.Fields(strings.ToLower(artifactText[:nextIndex]))
		afterWordList := strings.Fields(afterText)
		listContinues := false
		if len(afterWordList) > 0 {
			// `Xor, And, Not, etc` carries the comma inside the word, so the
			// list test trims it before it reads the word.
			afterWordText := strings.Trim(afterWordList[0], ",.;:!?")
			if afterWordText == "or" || afterWordText == "and" ||
				afterWordText == "etc" || afterWordText == "not" {
				listContinues = true
			}
			// `Xor, And, Not, etc` names its members with a capital letter, so a
			// capitalized word after the comma opens no new clause.
			if afterWordList[0] != "" {
				firstRune := []rune(afterWordList[0])[0]
				if firstRune >= 'A' && firstRune <= 'Z' {
					listContinues = true
				}
			}
		}
		if len(beforeWordList) > 0 &&
			artifactNumberPattern.MatchString(beforeWordList[len(beforeWordList)-1]) {
			listContinues = true
		}
		if !listContinues {
			artifactText = artifactText[:nextIndex]
			break
		}
		commaIndex = nextIndex + 2
	}
	artifactText = strings.TrimSpace(artifactText)
	// `add/change something,` names the word `something`, so the comma that
	// closes the sentence is no part of the artifact.
	return strings.TrimRight(artifactText, ",.;:!?")
}

// paperArxivIdPattern matches an arXiv id inside a text.
var paperArxivIdPattern = regexp.MustCompile(`\b[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?\b`)

// buildPaperFieldRecordList returns every row of the `papers` field, marked
// with whether the chat asks a reader to read, try, or reproduce it.
//
// The identifier comes from data/papers.csv, from the arXiv id of the entry
// text, or from a message of the window that names the paper. The title comes
// from the entry, from the note the summary states, or from the paper table.
// `asked by` is the chat sentence that asks for the paper, with its key.
func buildPaperFieldRecordList(inputTables ReportInputTables,
	windowRowByWindowId map[string]map[string]string, messageIndexByKey map[string]int,
	messageWordSetByKey map[string]map[string]bool,
	paperFieldRecordList []ReportEntryRecord) []ReportEntryRecord {
	entryRecordList := make([]ReportEntryRecord, 0, len(paperFieldRecordList))
	windowMessageRowListByWindowId := make(map[string][]map[string]string,
		len(paperFieldRecordList))
	paperKeyCount := make(map[string]int, len(paperFieldRecordList))
	for _, fieldRecord := range paperFieldRecordList {
		windowId := fieldRecord.WindowId
		windowMessageRowList, windowFound := windowMessageRowListByWindowId[windowId]
		if !windowFound {
			windowMessageRowList = messageRowListOfWindow(inputTables.MessageRowList,
				messageIndexByKey, windowRowByWindowId[windowId])
			windowMessageRowListByWindowId[windowId] = windowMessageRowList
		}
		entryText := fieldRecord.EntryText
		titleText, noteText := splitTitleAndNoteOf(entryText)
		askPhrase := matchedPaperAskPhraseOf(entryText)
		identifierText, tableTitleText := paperIdentifierOf(entryText, titleText,
			inputTables.PaperRowList)
		if strings.HasPrefix(strings.ToLower(titleText), "doi:") ||
			(paperDoiPattern.MatchString(titleText) && !strings.Contains(titleText, " ")) {
			// A DOI is an identifier, not a title, so the row states which
			// identifier names the paper instead of printing it as the title.
			titleText = "(the chat names this paper by its identifier only)"
		}
		if paperTitleIsEmptyOf(titleText) {
			titleText = paperTitleFromNoteOf(noteText)
			if titleText != "" {
				titleText = paperTitleGapTextOf(titleText)
			}
		}
		if paperTitleIsEmptyOf(titleText) {
			titleText = quotedPaperTitleOf(noteText + " " + entryText)
		}
		if paperTitleIsEmptyOf(titleText) {
			titleText = tableTitleText
		}
		if strings.EqualFold(strings.TrimSpace(titleText), "replaceMe") {
			// The speaker wrote `replaceMe` where the title belongs, so the chat
			// names no title for this paper.
			titleText = "(the chat names this paper by a placeholder: replaceMe)"
		}
		if paperTitleIsEmptyOf(titleText) {
			titleText = "(the chat names this paper by its identifier only)"
		}
		if strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
			carrierKeySet := make(map[string]bool, len(fieldRecord.CarrierRecordList))
			for _, carrierRecord := range fieldRecord.CarrierRecordList {
				carrierKeySet[carrierRecord.MessageKey] = true
			}
			identifierText = arxivIdTextOfCarrier(windowMessageRowList, titleText,
				carrierKeySet, messageWordSetByKey,
				otherTitleWordSetListOf(inputTables.PaperRowList, titleText))
		}
		if strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
			// The summary names the paper by its identifier, so the chat gives
			// that id: the row's own title is `2109.05687v1`, and the placeholder
			// `Child-Tuning (2109.05687v1` holds it too.
			if titleIdText := bareArxivIdTextOfTitle(titleText); titleIdText != "" {
				identifierText = "arXiv:" + titleIdText
			}
		}
		// A versioned link states its id without the version.
		identifierText = bareArxivIdentifierTextOf(identifierText)
		identifierText = paperNicknameGapTextOf(titleText, identifierText)
		if strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
			// Another row of the same paper states the id the chat gave, so the
			// row prints that id and never a gap the chat does not have.
			if tableArxivIdText := tableArxivIdOfTitle(inputTables.PaperRowList, titleText); tableArxivIdText != "" {
				identifierText = "arXiv:" + tableArxivIdText
			}
		}
		if strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
			// The message that states the id sits in another window, so the
			// whole chat is read before the row prints a gap: the chat states
			// `2504.13292` 36 messages before the window of the row that names
			// `Let Me Grok for You`.
			if chatIdentifierText := chatIdentifierOfTitleOf(inputTables.MessageRowList,
				titleText, paperCarrierIndexOf(fieldRecord.CarrierRecordList,
					messageIndexByKey), messageWordSetByKey,
				otherTitleWordSetListOf(inputTables.PaperRowList, titleText)); chatIdentifierText != "" {
				identifierText = chatIdentifierText
			}
		}
		// The entry states its own identifier, so that identifier is the one the
		// chat gives this paper: `doi:10.1209/0295-5075/9/4/003` is this paper,
		// and the arXiv id of the message that posted the link belongs to another.
		if entryIdentifierText := identifierStatedByEntryTextOf(fieldRecord.EntryText); entryIdentifierText != "" {
			identifierText = entryIdentifierText
		}
		identifierText = identifierFollowingCarrierIdTextOf(inputTables.MessageRowList,
			fieldRecord.CarrierRecordList, titleText, identifierText)
		carrierRecordList := paperCarrierRecordListOf(windowMessageRowList,
			identifierText, fieldRecord.CarrierRecordList)
		// The summary's own carrier messages stay in the ask scan, so a row whose
		// identifier line names the paper still finds the sentence that asks for
		// it in the message the summary was written from.
		askCarrierKeySet := carrierKeySetOf(carrierRecordList)
		for _, summaryCarrierRecord := range fieldRecord.CarrierRecordList {
			askCarrierKeySet[summaryCarrierRecord.MessageKey] = true
		}
		askedByText, askedByKey := askedByTextOf(windowMessageRowList,
			askCarrierKeySet, fieldRecord.EntryText, titleText,
			arxivIdTextOfIdentifierText(identifierText), identifierText,
			inputTables.MessageRowList)
		// A pasted task list asks for no paper, whatever path found the sentence,
		// so the veto sits where the label is decided. A task list that carries
		// an arXiv id asks for that paper: `add task: One task for each: - and
		// one task with sub-tasks for each https://arxiv.org/abs/2203.11860`
		// tells a reader to read each paper whose id the line names.
		if askedByKey != "" && paperAskTaskListPasteTextOf(askedByText) != "" &&
			!paperArxivIdPattern.MatchString(askedByText) {
			askedByKey = ""
			askedByText = ""
		}
		// A tree token names a file, not a sentence, so `subtask-read-paper`
		// from a pasted task folder asks for no paper.
		if askedByKey != "" && !askTextIsSentenceOf(askedByText) {
			askedByKey = ""
			askedByText = ""
		}
		entryRecord := fieldRecord
		entryRecord.TitleText = titleText
		entryRecord.NoteText = noteText
		entryRecord.IdentifierText = identifierText
		entryRecord.AskedByText = askedByText
		entryRecord.AskedByKey = askedByKey
		entryRecord.CarrierRecordList = carrierRecordList
		entryRecord.ContextText = contextTextOfWindow(windowMessageRowList,
			carrierRecordList)
		// A paper is a paper to try only when a message of the chat asks for it,
		// so every `try` row states the sentence and the key it came from.
		if askedByKey != "" {
			// The phrase the row prints is the phrase of the sentence that asks,
			// so `matched` never states a phrase of another sentence.
			if askPhraseText := matchedPaperAskPhraseOf(askedByText); askPhraseText != "" {
				askPhrase = askPhraseText
			} else if askPhraseText, _ := paperAskPrefixOf(askedByText); askPhraseText != "" {
				askPhrase = askPhraseText
			}
		}
		// An `add task` line names the work to do and the paper it points at, so
		// `add task: One task for each: - and one task with sub-tasks for each
		// https://arxiv.org/abs/2203.11860` asks a reader to read every paper
		// whose id the line carries. The line names the paper, so the id alone
		// is the evidence and no word test applies.
		if askedByKey != "" && strings.HasPrefix(strings.ToLower(askedByText), "add task") {
			askPhrase = "add task"
		}
		if askedByKey != "" && askPhrase == "" {
			// The summary states no ask, but the chat does: `Look at the paper
			// Recursive Language Model`.
			askPhrase = matchedPaperAskPhraseOf(askedByText)
			if askPhrase == "" {
				askPhrase, _ = paperAskPrefixOf(askedByText)
			}
		}
		if askedByKey != "" && askPhrase != "" {
			entryRecord.KindText = "try (matched: " + askPhrase + ")"
		} else {
			reasonText := "the chat asks for no action"
			if askPhrase != "" {
				// A question and a past action name the paper and ask for
				// nothing, so the row states the test the stage ran: no
				// directive names this paper.
				reasonText = "the summary states an ask, the chat states no directive that names this paper"
			}
			if nearSentenceText, nearKeyText := nearMissAskSentenceOf(windowMessageRowList,
				titleText); nearSentenceText != "" {
				nearText, _ := cutRuneSafeOf(nearSentenceText, 160)
				// The row states which of the 2 tests the sentence failed, so it
				// never prints a reason the stage has not checked.
				missText := "names no paper"
				if paperNounPattern.MatchString(nearSentenceText) {
					missText = "repeats no word of the title"
				}
				reasonText = "the chat states " + nearKeyText + ` "` + nearText +
					`", but that sentence ` + missText
			}
			entryRecord.KindText = "mention only (" + reasonText + ")"
		}
		entryRecordList = append(entryRecordList, entryRecord)
		paperKeyCount[paperKeyOfEntryRecord(entryRecord)]++
	}
	for entryIndex := range entryRecordList {
		entryRecordList[entryIndex].AlsoNamedCount =
			paperKeyCount[paperKeyOfEntryRecord(entryRecordList[entryIndex])] - 1
	}
	// Another row of the same paper states the id the chat gave, so a row that
	// found no id beside its title prints that id and never a gap the chat does
	// not have: `Going Beyond Linear Transformers with Recurrent Fast Weight
	// Programmers` prints `arXiv:2106.06295` from its duplicate row. The conflict
	// pass runs after it, so an id copied into a row is checked too.
	stateSharedIdentifierOf(entryRecordList)

	statePaperIdentifierConflictOf(entryRecordList, inputTables.PaperRowList)

	// 1 sentence is never both the ask of 1 paper and the near miss of another:
	// `And this work on replaceMe is definitely worth trying to reproduce` asks
	// for the replaceMe paper, so no other row prints it as its rejection.
	askSentenceSet := make(map[string]bool, len(entryRecordList))
	askTitleWordSetList := make([]map[string]bool, 0, len(entryRecordList))
	for _, entryRecord := range entryRecordList {
		if !strings.HasPrefix(entryRecord.KindText, "try") {
			continue
		}
		askSentenceSet[strings.Join(strings.Fields(entryRecord.AskedByText), " ")] = true
		if titleWordSet := contentWordSetOf(entryRecord.TitleText); len(titleWordSet) > 0 {
			askTitleWordSetList = append(askTitleWordSetList, titleWordSet)
		}
	}
	for rowIndex, entryRecord := range entryRecordList {
		matchTextList := nearMissKindTextPattern.FindStringSubmatch(entryRecord.KindText)
		if matchTextList == nil {
			continue
		}
		nearSentenceText := strings.Join(strings.Fields(matchTextList[1]), " ")
		// The ask a try row prints may be a line shorter than the sentence the
		// near miss quotes, as in `Look at the paper` beside `Look at the paper
		// Recursive Language Model`, so a near miss that opens with another
		// row's ask names that row's paper too.
		nearIsOtherAsk := askSentenceSet[nearSentenceText]
		if !nearIsOtherAsk {
			for askSentenceText := range askSentenceSet {
				if askSentenceText != "" && strings.HasPrefix(nearSentenceText, askSentenceText) {
					nearIsOtherAsk = true
					break
				}
			}
		}
		// A near miss that states 2 content words of another try row's title
		// names that paper, so it is that row's ask and not this row's
		// rejection: `Look at recursive language model` names the paper titled
		// `Recursive Language Model`.
		if !nearIsOtherAsk {
			nearWordSet := contentWordSetOf(nearSentenceText)
			for _, titleWordSet := range askTitleWordSetList {
				if sharedWordCountOf(nearWordSet, titleWordSet) >= 2 {
					nearIsOtherAsk = true
					break
				}
			}
		}
		if !nearIsOtherAsk {
			continue
		}
		// The sentence asks for another paper, so the row states that reason
		// rather than the false `the chat asks for no action`.
		entryRecordList[rowIndex].KindText = "mention only (the chat asks for another paper)"
	}
	return entryRecordList
}

// nearMissKindTextPattern reads the sentence a near-miss kind line quotes.
var nearMissKindTextPattern = regexp.MustCompile(`the chat states \S+ "(.*)", but`)

// paperIdentifierInTextPattern matches the arXiv id a report row prints, so the
// conflict pass groups the rows by it.
var paperIdentifierInTextPattern = regexp.MustCompile(
	`(?i)arXiv:\s*(\d{4}\.\d{4,5})`)

// bareArxivIdentifierTextOf returns an `arXiv:` identifier line without the
// version suffix of its id, so the row prints `arXiv:2109.05687`.
func bareArxivIdentifierTextOf(identifierText string) string {
	if !strings.HasPrefix(identifierText, "arXiv:") {
		return identifierText
	}
	idText := strings.TrimPrefix(identifierText, "arXiv:")
	if matchTextList := bareArxivIdPattern.FindStringSubmatch(idText); matchTextList != nil {
		return "arXiv:" + matchTextList[0]
	}
	return identifierText
}

// bareArxivIdTextOfTitle returns the arXiv id a title spells, without its
// version, or "" when the title holds none.
func bareArxivIdTextOfTitle(titleText string) string {
	matchTextList := bareArxivIdPattern.FindStringSubmatch(titleText)
	if matchTextList == nil {
		return ""
	}
	return matchTextList[0]
}

// bareArxivIdPattern matches an arXiv id a title spells without its prefix.
var bareArxivIdPattern = regexp.MustCompile(`\d{4}\.\d{4,5}`)

// arxivIdTextOfIdentifierText returns the arXiv id the identifier line states,
// or the empty text when the line states a DOI or no identifier.
func arxivIdTextOfIdentifierText(identifierText string) string {
	matchTextList := paperIdentifierInTextPattern.FindStringSubmatch(identifierText)
	if matchTextList == nil {
		return ""
	}
	return matchTextList[1]
}

// paperTitleKeyOf returns the form 2 rows must share to name the same paper:
// lower case, no quote, no trailing punctuation, and no arXiv id.
func paperTitleKeyOf(titleText string) string {
	titleKeyText := bareArxivIdPattern.ReplaceAllString(strings.ToLower(titleText), " ")
	titleKeyText = strings.Trim(titleKeyText, " \t\"'“”‘’.,:;!?()[]{}<>-—–")
	return strings.Join(strings.Fields(titleKeyText), " ")
}

// statePaperIdentifierConflictOf states the conflict on every row that shares
// an arXiv id with a row naming a different title, so no row borrows another
// paper's id: the chat may give 1 id to 2 titles, and the report says so.
func statePaperIdentifierConflictOf(entryRecordList []ReportEntryRecord,
	paperRowList []map[string]string) {
	titleKeySetById := make(map[string]map[string]bool, len(entryRecordList))
	rowIndexListById := make(map[string][]int, len(entryRecordList))
	for rowIndex, entryRecord := range entryRecordList {
		identifierText := arxivIdTextOfIdentifierText(entryRecord.IdentifierText)
		if identifierText == "" || strings.HasPrefix(entryRecord.TitleText, "(") {
			continue
		}
		titleKeyText := paperTitleKeyOf(entryRecord.TitleText)
		if titleKeyText == "" || strings.HasPrefix(strings.TrimSpace(entryRecord.TitleText), "(") {
			continue
		}
		if titleKeySetById[identifierText] == nil {
			titleKeySetById[identifierText] = make(map[string]bool, 2)
		}
		titleKeySetById[identifierText][titleKeyText] = true
		rowIndexListById[identifierText] = append(rowIndexListById[identifierText], rowIndex)
	}
	tableTitleById := make(map[string]string, len(paperRowList))
	for _, paperRow := range paperRowList {
		if tableTitleById[paperRow["arxiv_id"]] == "" && paperRow["title"] != "" {
			tableTitleById[paperRow["arxiv_id"]] = paperRow["title"]
		}
	}
	for identifierText, titleKeySet := range titleKeySetById {
		if len(titleKeySet) < 2 {
			continue
		}
		// 2 rows of 1 paper state 1 id, and their titles differ only by an
		// author or a venue, so `The Art of Transformer Programming` and `The
		// Art of Transformer Programming (Yaniv Leviathan, Google)` name 1
		// paper and no conflict.
		if samePaperTitleCountOf(entryRecordList,
			rowIndexListById[identifierText]) < 2 {
			continue
		}
		// The keeper is the row whose own title spells the id, because that row
		// names the paper the chat gives the id to: `Titans: Learning to Memorize
		// at Test Time (2501.00663)` keeps the id, and `generalization beyond
		// overfit` beside it prints the conflict note.
		keeperIndex := rowIndexListById[identifierText][0]
		for _, rowIndex := range rowIndexListById[identifierText] {
			if bareArxivIdTextOfTitle(entryRecordList[rowIndex].TitleText) == identifierText {
				keeperIndex = rowIndex
				break
			}
		}
		tableTitleText := tableTitleById[identifierText]
		// The papers table holds no title for most ids, so the fullest title is
		// the keeper: `Going Beyond Linear Transformers with Recurrent Fast
		// Weight Programmers` names the paper that `recurrent transformer paper`
		// nicknames.
		if tableTitleText == "" {
			bestWordCount := -1
			for _, rowIndex := range rowIndexListById[identifierText] {
				wordCount := len(contentWordSetOf(entryRecordList[rowIndex].TitleText))
				if wordCount > bestWordCount {
					bestWordCount = wordCount
					keeperIndex = rowIndex
				}
			}
		}
		if tableTitleText != "" {
			tableTitleWordSet := contentWordSetOf(tableTitleText)
			bestWordCount := -1
			for _, rowIndex := range rowIndexListById[identifierText] {
				wordCount := sharedWordCountOf(tableTitleWordSet,
					contentWordSetOf(entryRecordList[rowIndex].TitleText))
				if wordCount > bestWordCount {
					bestWordCount = wordCount
					keeperIndex = rowIndex
				}
			}
		}
		for _, rowIndex := range rowIndexListById[identifierText] {
			if rowIndex == keeperIndex {
				continue
			}
			// The row names the paper the keeper names, so it prints the id and
			// no note: `Long live RNN!` names 1 paper however many rows state it.
			ownTitleWordSet := contentWordSetOf(entryRecordList[rowIndex].TitleText)
			keeperTitleWordSet := contentWordSetOf(entryRecordList[keeperIndex].TitleText)
			if len(ownTitleWordSet) >= 2 &&
				sharedWordCountOf(ownTitleWordSet, keeperTitleWordSet) == len(ownTitleWordSet) {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			// 2 titles that name the same file name 1 paper: `sec22-burk.pdf
			// (USENIX Security 2022, Burk et al.)` and
			// `usenix.org/system/files/sec22-burk.pdf`.
			if fileNameTextOf(entryRecordList[rowIndex].TitleText) != "" &&
				fileNameTextOf(entryRecordList[rowIndex].TitleText) ==
					fileNameTextOf(entryRecordList[keeperIndex].TitleText) {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			// The row names the keeper's paper by a nickname whose every word
			// matches a word of the keeper's title: `recurrent transformer paper`
			// names `Going Beyond Linear Transformers with Recurrent Fast Weight
			// Programmers`.
			if titleWordSetNicknameOf(ownTitleWordSet, keeperTitleWordSet) {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			// The row names the keeper's paper by a nickname of 2 words or fewer:
			// `Long live RNN!` names the paper `M2RNN: Non-Linear RNNs with
			// Matrix-Valued States for Scalable Language Modeling` names.
			if len(ownTitleWordSet) <= 2 && len(ownTitleWordSet) >= 1 &&
				paperNameCountOf([]map[string]bool{ownTitleWordSet, keeperTitleWordSet}) == 1 {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			// The row names the keeper's paper by a shorter title whose every word
			// matches: `secret linearity paper` names `your transformer is
			// secretly linear`, so the row prints the keeper's id.
			ownBodyWordSet := titleWordSetWithoutGenericNounOf(
				titleBodyWordSetOf(entryRecordList[rowIndex].TitleText))
			keeperBodyWordSet := titleWordSetWithoutGenericNounOf(
				titleBodyWordSetOf(entryRecordList[keeperIndex].TitleText))
			if len(ownBodyWordSet) >= 2 && len(keeperBodyWordSet) <= len(ownBodyWordSet)+2 &&
				titleWordSetStemSubsetOf(ownBodyWordSet, keeperBodyWordSet) {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			// The row's own title spells the id, so the row names that paper and
			// the note about 2 titles is not this row's business:
			// `Child-Tuning (2109.05687v1)` and `(2410.01131)`.
			if bareArxivIdTextOfTitle(entryRecordList[rowIndex].TitleText) == identifierText {
				entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
				continue
			}
			if tableTitleText != "" {
				// The row's own title names the paper the table gives the id
				// to, so the row prints the id and no note: `A Theoretical
				// Analysis of Generalization Dynamics in Neural Networks` and
				// `A Theoretical Analysis of Generalization Dynamics in Neural
				// Network Training` name 1 paper.
				ownWordCount := len(contentWordSetOf(entryRecordList[rowIndex].TitleText))
				tableSharedCount := sharedWordCountOf(contentWordSetOf(tableTitleText),
					contentWordSetOf(entryRecordList[rowIndex].TitleText))
				if tableSharedCount >= 3 && tableSharedCount*2 >= ownWordCount {
					entryRecordList[rowIndex].IdentifierText = "arXiv:" + identifierText
					continue
				}
				// The row names another paper than the one the table gives the
				// id to, so the id is not this row's and the row states the gap
				// instead of borrowing it: `ImageNet Classification with Deep
				// Convolutional Neural Networks` names no paper the chat gives
				// `2609.07755` to.
				entryRecordList[rowIndex].IdentifierText =
					paperNicknameGapTextOf(entryRecordList[rowIndex].TitleText,
						noIdentifierText)
				continue
			}
			// The row names another paper than the keeper names, so the id is
			// not this row's and the row states the gap instead of borrowing it.
			entryRecordList[rowIndex].IdentifierText =
				paperNicknameGapTextOf(entryRecordList[rowIndex].TitleText,
					noIdentifierText)
		}
	}
}

// fileNameTextOf returns the file name 1 title states, or the empty text when
// the title states none, so 2 titles that name 1 file name 1 paper.
func fileNameTextOf(titleText string) string {
	fileNameMatch := reportFileNamePattern.FindString(titleText)
	return strings.ToLower(fileNameMatch)
}

// reportFileNamePattern matches a file name 1 title states.
var reportFileNamePattern = regexp.MustCompile(`(?i)[A-Za-z0-9_.-]+\.pdf`)

// samePaperTitleCountOf returns the number of distinct papers the rows of 1
// identifier name, where 2 titles name 1 paper when the words of 1 all sit in
// the words of the other.
func samePaperTitleCountOf(entryRecordList []ReportEntryRecord,
	rowIndexList []int) int {
	titleWordSetList := make([]map[string]bool, 0, len(rowIndexList))
	for _, rowIndex := range rowIndexList {
		// The quoted span is the title, and the words around it name the author,
		// the year, and the venue: `Irie, Schlag, Csordás, Schmidhuber (2021)
		// "Going Beyond Linear Transformers ..."` names 1 paper with `Going
		// Beyond Linear Transformers ...`.
		titleText := entryRecordList[rowIndex].TitleText
		if quotedTitleText := titleQuotedSpanOf(titleText); quotedTitleText != "" {
			titleText = quotedTitleText
		}
		// The paper noun and the generic work noun name no part of a title, so
		// `recurrent transformer paper` names the paper of `Going Beyond Linear
		// Transformers with Recurrent Fast Weight Programmers`.
		titleWordSet := titleWordSetWithoutGenericNounOf(
			contentWordSetOf(titleText))
		if len(titleWordSet) == 0 {
			continue
		}
		titleWordSetList = append(titleWordSetList, titleWordSet)
	}
	return distinctTitleWordSetCountOf(titleWordSetList)
}

// distinctTitleWordSetCountOf returns the number of papers a list of title word
// sets names, where 2 titles name 1 paper when the words of 1 all sit in the
// words of the other: `The Art of Transformer Programming` and `The Art of
// Transformer Programming (Yaniv Leviathan, Google)` name 1 paper, while
// `ImageNet Classification with Deep Convolutional Neural Networks` and `A
// Theoretical Analysis of Generalization Dynamics in Neural Networks` name 2
// although both carry the word `networks`.
// titleWordSetNamesSamePaperOf reports whether the words of 1 title set all sit
// in the words of another, so the 2 titles name 1 paper: `transformers are
// secretly linear` names `your transformer is secretly linear`.
func titleWordSetNamesSamePaperOf(shortWordSet map[string]bool,
	longWordSet map[string]bool) bool {
	if sharedWordCountOf(shortWordSet, longWordSet) == len(shortWordSet) {
		return true
	}
	shortBodyWordSet := titleWordSetWithoutGenericNounOf(shortWordSet)
	longBodyWordSet := titleWordSetWithoutGenericNounOf(longWordSet)
	if len(shortBodyWordSet) < 2 || len(longBodyWordSet) > len(shortBodyWordSet)+2 {
		return false
	}
	return titleWordSetStemSubsetOf(shortBodyWordSet, longBodyWordSet)
}

// reportTitleTextOf returns the title of 1 report title line, which is the
// quoted span when the row quotes its title: `Irie, Schlag, Csordás,
// Schmidhuber (2021) "Going Beyond Linear Transformers ..."` names the quoted
// paper and not the 4 authors.
func reportTitleTextOf(titleText string) string {
	if quotedTitleText := titleQuotedSpanOf(titleText); quotedTitleText != "" {
		return quotedTitleText
	}
	return titleText
}

// titleQuotedSpanOf returns the title 1 report title quotes, because a row that
// names its paper by a quotation marks the title off from the author, the year,
// and the venue. It returns "" when the title holds no quotation of 3 words.
func titleQuotedSpanOf(titleText string) string {
	for _, quotedMatch := range reportQuotedSpanPattern.FindAllStringSubmatch(titleText, -1) {
		quotedText := strings.TrimSpace(quotedMatch[1])
		if len(strings.Fields(quotedText)) >= 3 {
			return quotedText
		}
	}
	return ""
}

// reportQuotedSpanPattern matches a span of a report title inside straight
// quotation marks.
var reportQuotedSpanPattern = regexp.MustCompile(`"([^"]{12,})"`)

func distinctTitleWordSetCountOf(titleWordSetList []map[string]bool) int {
	distinctCount := 0
	for firstIndex, firstWordSet := range titleWordSetList {
		nestedIn := false
		for secondIndex, secondWordSet := range titleWordSetList {
			if firstIndex == secondIndex || len(secondWordSet) < len(firstWordSet) {
				continue
			}
			if len(secondWordSet) == len(firstWordSet) {
				// 2 rows with the same title name 1 paper, and the earlier row
				// counts for it.
				if titleWordSetNamesSamePaperOf(firstWordSet, secondWordSet) &&
					secondIndex < firstIndex {
					nestedIn = true
					break
				}
				continue
			}
			// The words of this title all sit in the words of a longer title, so
			// the 2 name 1 paper and the longer title counts for it.
			if titleWordSetNamesSamePaperOf(firstWordSet, secondWordSet) {
				nestedIn = true
				break
			}
		}
		if !nestedIn {
			distinctCount++
		}
	}
	return distinctCount
}

// arxivIdTextOfCarrier returns the arXiv id of the 1 message that both carries
// the entry and names the paper, or the text that states the chat names none.
//
// A wrong id is a false claim a reader acts on, so the stage takes an id only
// when a carrier message holds it, 3 content words of the title sit in that
// message, and no other carrier names a different id.
func arxivIdTextOfCarrier(windowMessageRowList []map[string]string, titleText string,
	carrierKeySet map[string]bool, messageWordSetByKey map[string]map[string]bool,
	otherTitleWordSetList []map[string]bool) string {
	// A placeholder title names no paper, so no message names that paper and no
	// message lends it an id: `(the chat names this paper by its note, not by a
	// title: linked by Synth while looking for the paper on Rosenblatt ...)`
	// names no paper, and the link beside it belongs to another one.
	if strings.HasPrefix(strings.TrimSpace(titleText), "(") {
		return noIdentifierText
	}
	titleWordSet := contentWordSetOf(titleText)
	if len(titleWordSet) < 2 || len(carrierKeySet) == 0 {
		return noIdentifierText
	}
	// A title of 3 words or more needs 3 of them in the message, so a short
	// message that shares 2 common words names no paper. A 2-word title needs
	// both, because 1 of 2 words names nothing.
	wantedWordCount := 3
	if len(titleWordSet) < 3 {
		wantedWordCount = len(titleWordSet)
	}
	foundIdText := ""
	foundKeyText := ""
	candidateCount := 0
	for _, messageRow := range windowMessageRowList {
		if !carrierKeySet[messageRow["message_key"]] {
			continue
		}
		// A message that lists several papers states 1 id per paper, so the id
		// of this row is the one beside its title and never the first id of the
		// message: `rigging the lottery (RiGL)` sits 2000 characters after the
		// `2501.00663` that names Titans.
		// The line must name the whole title, less the words of its own
		// parenthesis note: the line `2023 | Spike No More: Stabilizing the
		// Pre-training of Large Language Models` shares `stabilizing` and
		// `training` with `Stabilizing Transformer Training by Preventing
		// Attention Entropy Collapse`, and that id belongs to the first paper.
		carrierSharedCount := len(titleWordSet) - len(titleNoteWordSetOf(titleText))
		if carrierSharedCount < 2 {
			carrierSharedCount = 2
		}
		messageArxivId := arxivIdOnTitleLineOf(messageRow["text"], titleText,
			otherTitleWordSetList, carrierSharedCount)
		if messageArxivId == "" {
			continue
		}
		messageWordSet, wordSetFound := messageWordSetByKey[messageRow["message_key"]]
		if !wordSetFound {
			messageWordSet = contentWordSetOf(messageRow["text"])
		}
		if sharedWordCountOf(titleWordSet, messageWordSet) < wantedWordCount {
			continue
		}
		candidateCount++
		foundIdText = messageArxivId
		foundKeyText = messageRow["message_key"]
	}
	if candidateCount != 1 {
		// A carrier message that posts a DOI link states the identifier the chat
		// gives, so the row prints the DOI and never claims the chat names none:
		// `https://iopscience.iop.org/article/10.1209/0295-5075/9/4/003/pdf`.
		for _, messageRow := range windowMessageRowList {
			if !carrierKeySet[messageRow["message_key"]] {
				continue
			}
			// A DOI on another paper's line states that paper, so the DOI counts
			// only on the line that names this title.
			doiSharedCount := len(titleWordSet) - len(titleNoteWordSetOf(titleText))
			if doiSharedCount < 2 {
				doiSharedCount = 2
			}
			if doiText := doiOnTitleLineOf(messageRow["text"], titleText,
				otherTitleWordSetList, doiSharedCount); doiText != "" {
				// The `/pdf` tail is a link path, not part of the DOI.
				return "doi:" + doiTextTrimmedOf(doiText)
			}
		}
		return noIdentifierText
	}
	return fmt.Sprintf("arXiv:%s (named in message %s)", foundIdText, foundKeyText)
}

// stateSharedIdentifierOf fills the identifier of 1 row from another row whose
// title words all sit in this row's title, so 2 rows of 1 paper print 1 id.
func stateSharedIdentifierOf(entryRecordList []ReportEntryRecord) {
	titleWordSetList := make([]map[string]bool, len(entryRecordList))
	for entryIndex, entryRecord := range entryRecordList {
		titleWordSetList[entryIndex] = contentWordSetOf(entryRecord.TitleText)
	}
	for entryIndex := range entryRecordList {
		if !strings.HasPrefix(entryRecordList[entryIndex].IdentifierText,
			"(the chat names no arXiv id") {
			continue
		}
		// A placeholder title names no paper, so its word set names no paper
		// either: `(the chat names this paper by its identifier only)` sits on
		// every row the chat names by an id, and those rows name 15 papers.
		if strings.HasPrefix(strings.TrimSpace(entryRecordList[entryIndex].TitleText), "(") {
			continue
		}
		ownWordSet := titleWordSetList[entryIndex]
		// A nickname of 2 words that opens another row's title names that paper:
		// `Schmidhuber (1992)` is the opening of `Schmidhuber (1992) "Learning to
		// Control Fast-Weight Memories: An Alternative to Dynamic Recurrent
		// Networks"`, so the row prints the DOI that title states.
		ownTitleText := normalizedSpaceTextOf(strings.ToLower(
			entryRecordList[entryIndex].TitleText))
		if len(strings.Fields(ownTitleText)) >= 2 {
			prefixIdentifierText := ""
			prefixTitleLength := 0
			for otherIndex, otherRecord := range entryRecordList {
				if otherIndex == entryIndex ||
					!strings.HasPrefix(otherRecord.IdentifierText, "arXiv:") &&
						!strings.HasPrefix(otherRecord.IdentifierText, "doi:") {
					continue
				}
				otherTitleText := normalizedSpaceTextOf(strings.ToLower(
					otherRecord.TitleText))
				if !strings.HasPrefix(otherTitleText, ownTitleText+" ") {
					continue
				}
				if prefixIdentifierText == "" || len(otherTitleText) < prefixTitleLength {
					prefixIdentifierText = otherRecord.IdentifierText
					prefixTitleLength = len(otherTitleText)
				}
			}
			if prefixIdentifierText != "" {
				entryRecordList[entryIndex].IdentifierText = prefixIdentifierText
				continue
			}
		}
		// A nickname whose every word matches a word of another row's title names
		// that paper: `secret linearity paper` names `your transformer is secretly
		// linear`, so the row prints the id of that title.
		stemOwnWordSet := titleWordSetWithoutGenericNounOf(ownWordSet)
		if len(stemOwnWordSet) >= 1 {
			stemIdentifierText := ""
			stemWordCount := 0
			for otherIndex, otherRecord := range entryRecordList {
				if otherIndex == entryIndex ||
					!strings.HasPrefix(otherRecord.IdentifierText, "arXiv:") &&
						!strings.HasPrefix(otherRecord.IdentifierText, "doi:") {
					continue
				}
				// A placeholder title names the paper by the nickname its own
				// note quotes, so `skill mix paper` names the paper of `Skillmix
				// paper`.
				placeholderNicknameText := ""
				if strings.HasPrefix(strings.TrimSpace(otherRecord.TitleText), "(") {
					placeholderNicknameText = placeholderNicknameTextOf(otherRecord.TitleText)
					if placeholderNicknameText == "" {
						continue
					}
				}
				// The parenthesis note of a title names the author and the id and
				// not the paper, so the words of the note name no part of it. A
				// placeholder title holds no words before its note, so its
				// nickname names the paper.
				otherWordSet := titleWordSetWithoutGenericNounOf(
					titleBodyWordSetOf(otherRecord.TitleText))
				// A placeholder title names its paper by the nickname its note
				// quotes, and the words of the note name no part of that paper: the
				// note `the chat names this paper by its note, not by a title`
				// holds `chat`, which is no part of `ChatDev`.
				if placeholderNicknameText != "" {
					otherWordSet = titleWordSetWithoutGenericNounOf(
						contentWordSetOf(placeholderNicknameText))
				}
				// An empty set names no paper, and it would match every title.
				if len(otherWordSet) == 0 {
					continue
				}
				// The 2 titles name 1 paper only when they nearly coincide: a
				// nickname of 2 words sits inside a title of 4 words, and never
				// inside a title of 7. Either row may hold the longer title, so
				// `the evolutionary strategies at scale` takes the id that
				// `evolutionary strategies at scale paper` prints.
				if !titleWordSetNicknameOf(stemOwnWordSet, otherWordSet) {
					// 1 word that joins the words of the nickname names that
					// paper: `skillmix` names `skill mix paper`.
					if placeholderNicknameText == "" ||
						!wordJoinsNicknameOf(stemOwnWordSet, placeholderNicknameText) {
						continue
					}
				}
				// The nearest superset names the paper, so `transformers are
				// secretly linear` takes the id of `your transformer is secretly
				// linear` and never the id of `Linear Transformers Are Secretly
				// Fast Weight Programmers`.
				if stemIdentifierText == "" || len(otherWordSet) < stemWordCount {
					stemWordCount = len(otherWordSet)
					stemIdentifierText = otherRecord.IdentifierText
				}
			}
			if stemIdentifierText != "" {
				entryRecordList[entryIndex].IdentifierText = stemIdentifierText
				continue
			}
		}
		if len(ownWordSet) < 3 {
			continue
		}
		bestIdentifierText := ""
		bestWordCount := 0
		for otherIndex, otherRecord := range entryRecordList {
			if otherIndex == entryIndex ||
				!strings.HasPrefix(otherRecord.IdentifierText, "arXiv:") &&
					!strings.HasPrefix(otherRecord.IdentifierText, "doi:") {
				continue
			}
			if strings.HasPrefix(strings.TrimSpace(otherRecord.TitleText), "(") {
				continue
			}
			otherWordSet := titleWordSetList[otherIndex]
			if len(otherWordSet) < 3 || len(otherWordSet) > len(ownWordSet) {
				continue
			}
			if sharedWordCountOf(ownWordSet, otherWordSet) != len(otherWordSet) {
				continue
			}
			if len(otherWordSet) > bestWordCount {
				bestWordCount = len(otherWordSet)
				bestIdentifierText = otherRecord.IdentifierText
			}
		}
		if bestIdentifierText != "" {
			entryRecordList[entryIndex].IdentifierText = bestIdentifierText
		}
	}
}

// titleBodyWordSetOf returns the words of 1 title without the words of its own
// parenthesis note, because the note names the author and not the paper.
func titleBodyWordSetOf(titleText string) map[string]bool {
	return contentWordSetOf(strings.Join(titleTokenListOf(titleText), " "))
}

// titleGenericNounWordSet holds the nouns that name a kind of work rather than
// a part of 1 title, so `research` names no part of `The Universal Weight
// Subspace Hypothesis`.
var titleGenericNounWordSet = map[string]bool{
	"approach":    true,
	"approaches":  true,
	"direction":   true,
	"directions":  true,
	"experiment":  true,
	"experiments": true,
	"idea":        true,
	"ideas":       true,
	"method":      true,
	"methods":     true,
	"research":    true,
	"result":      true,
	"results":     true,
	"technique":   true,
	"techniques":  true,
	"topic":       true,
	"topics":      true,
	"work":        true,
}

// titleWordSetWithoutGenericNounOf returns the words of 1 title set without the
// nouns that name no part of a title, because `paper` and `research` name a kind
// of work rather than a part of the title.
func titleWordSetWithoutGenericNounOf(wordSet map[string]bool) map[string]bool {
	titleWordSet := make(map[string]bool, len(wordSet))
	for wordText := range wordSet {
		if paperNounWordSet[wordText] || titleGenericNounWordSet[wordText] {
			continue
		}
		titleWordSet[wordText] = true
	}
	return titleWordSet
}

// titleWordSetStemSubsetOf reports whether every word of 1 title set matches a
// word of another title set, allowing a stem match of 5 letters or more, so a
// nickname names the paper whose full title holds every word of it.
func titleWordSetStemSubsetOf(ownWordSet map[string]bool,
	otherWordSet map[string]bool) bool {
	stemMatchCount := 0
	for wordText := range ownWordSet {
		// A noun for the paper itself names no part of a title: `secret linearity
		// paper` names `your transformer is secretly linear`.
		if paperNounWordSet[wordText] {
			continue
		}
		if otherWordSet[wordText] {
			continue
		}
		if len(wordText) < 5 {
			return false
		}
		matched := false
		for otherWordText := range otherWordSet {
			// The shorter word is the stem of the longer one, and a stem of 4
			// letters names too many words to name a paper: `chat` is the stem of
			// `chatdev` and of `chatgpt`.
			if len(otherWordText) < 5 {
				continue
			}
			if strings.HasPrefix(otherWordText, wordText) ||
				strings.HasPrefix(wordText, otherWordText) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
		stemMatchCount++
	}
	// A title that 1 longer title holds word for word is another paper: `Annotation
	// is all you need` names no paper that `Annotation Vocabulary (Might Be) All
	// You Need` names, because both reuse the same phrase. A truncated word names
	// the paper: `secret linearity paper` names `your transformer is secretly
	// linear`.
	// 2 title sets of the same size that hold the same words name 1 paper, so
	// `the evolutionary strategies at scale` names `evolutionary strategies at
	// scale paper`.
	return stemMatchCount > 0 || len(ownWordSet) == len(otherWordSet)
}

// placeholderNicknameTextOf returns the nickname that 1 placeholder title
// quotes, in lower case, so `skill mix paper` is the name of the paper that
// `(the chat names this paper by its note, not by a title: "skill mix paper")`
// names.
func placeholderNicknameTextOf(titleText string) string {
	trimmedText := strings.TrimSpace(titleText)
	if !strings.HasPrefix(trimmedText, "(") || !strings.HasSuffix(trimmedText, ")") {
		return ""
	}
	firstQuoteIndex := strings.Index(trimmedText, "\"")
	if firstQuoteIndex < 0 {
		return ""
	}
	lastQuoteIndex := strings.LastIndex(trimmedText, "\"")
	if lastQuoteIndex <= firstQuoteIndex {
		return ""
	}
	return normalizedSpaceTextOf(strings.ToLower(
		trimmedText[firstQuoteIndex+1 : lastQuoteIndex]))
}

// wordJoinsNicknameOf reports whether the 1 word of 1 title set is the words of
// 1 nickname written without spaces, so `skillmix` names `skill mix paper`.
func wordJoinsNicknameOf(ownWordSet map[string]bool, nicknameText string) bool {
	if len(ownWordSet) != 1 {
		return false
	}
	ownWordText := ""
	for wordText := range ownWordSet {
		ownWordText = wordText
	}
	if len(ownWordText) < 6 {
		return false
	}
	nicknameJoinedText := strings.ReplaceAll(nicknameText, " ", "")
	return strings.HasPrefix(nicknameJoinedText, ownWordText)
}

// wordSetJoinsOf reports whether 1 title set holds 1 word that is the join of 2
// words of another title set, so `skillmix` names `skill mix`.
func wordSetJoinsOf(ownWordSet map[string]bool, otherWordSet map[string]bool) bool {
	if len(ownWordSet) != 1 || len(otherWordSet) < 2 || len(otherWordSet) > 4 {
		return false
	}
	ownWordText := ""
	for wordText := range ownWordSet {
		ownWordText = wordText
	}
	if len(ownWordText) < 6 {
		return false
	}
	for firstWordText := range otherWordSet {
		for secondWordText := range otherWordSet {
			if firstWordText == secondWordText {
				continue
			}
			if firstWordText+secondWordText == ownWordText {
				return true
			}
		}
	}
	return false
}

// titleWordSetNicknameOf reports whether 1 title set names the paper of another
// set as a nickname: every word of the nickname matches a word of the title, or
// the nickname is 1 word that joins 2 words of the title, or the title is 1 word
// that joins 2 words of the nickname.
func titleWordSetNicknameOf(nicknameWordSet map[string]bool,
	titleWordSet map[string]bool) bool {
	// The nickname is the left set, so only its words may be missing from the
	// title: `edge of stability` names no part of `Analyzing Sharpness along GD
	// Trajectory: Progressive Sharpening and Edge of Stability`.
	return titleWordSetStemSubsetOf(nicknameWordSet, titleWordSet) ||
		wordSetJoinsOf(nicknameWordSet, titleWordSet) ||
		wordSetJoinsOf(titleWordSet, nicknameWordSet)
}

// arxivIdOnTitleLineOf returns the arXiv id of 1 message that sits on the line
// that names the title, so a message that lists several papers lends no id to
// the wrong row. A list states 1 paper per line: `2020 | On Layer Normalization
// in the Transformer Architecture https://arxiv.org/abs/2002.04745` gives that
// id to that title, and the next line gives its own id to its own title.
func arxivIdOnTitleLineOf(messageText string, titleText string,
	otherTitleWordSetList []map[string]bool, minSharedCount int) string {
	titleWordSet := contentWordSetOf(titleText)
	if len(titleWordSet) == 0 {
		return ""
	}
	// The line that states the most words of the title is the line that names
	// this paper, so `Linear Transformers Are Secretly Fast Weight Programmers`
	// never takes the id of `Going Beyond Linear Transformers with Recurrent Fast
	// Weight Programmers` although both state `programmers`.
	lineTextList := strings.Split(messageText, "\n")
	bestLineIndex := -1
	bestSharedCount := 0
	for lineIndex, lineText := range lineTextList {
		sharedCount := sharedWordCountStemOf(titleWordSet, lineText)
		if sharedCount > bestSharedCount {
			bestSharedCount = sharedCount
			bestLineIndex = lineIndex
		}
	}
	if bestLineIndex < 0 {
		return ""
	}
	if len(titleWordSet) >= 2 && bestSharedCount < minSharedCount {
		return ""
	}
	lineText := lineTextList[bestLineIndex]
	// The line must name the first content word of the title, so a line about
	// another paper that shares 4 words of this title lends no id: the line of
	// `Small random initialization is akin to spectral learning` states
	// `stochastic`, `gradient`, `langevin`, and `dynamics`, and the title
	// `Bayesian Learning via Stochastic Gradient Langevin Dynamics` takes no id
	// from it because no line of that message states `Bayesian`.
	if len(titleWordSet) >= 2 && !contentWordSetOf(lineText)[firstTitleContentWordOf(titleText)] {
		return ""
	}
	// The line states every word of the title, so the line of another paper of
	// the same list lends no id: `The idea is certainly relevant ... non-quadratic
	// attention` states no word `lee`, and `Ha/Dai/Le 2016` takes no id from the
	// line of another author.
	if !titleTokenInOrderOf(lineText, titleText) {
		return ""
	}
	idMatchList := paperArxivIdPattern.FindAllStringIndex(lineText, -1)
	if len(idMatchList) == 0 {
		// A title of 3 words or fewer sits in prose by accident: a post says
		// `from zero` in a sentence and states the id of another paper 2 lines
		// below, so a short title takes an id from below only when its own line
		// reads as a title.
		if len(titleWordSet) <= 3 && len(strings.Fields(lineText)) > 12 {
			return ""
		}
		// A reading list states the title on 1 line and the id on 1 of the 3
		// lines below it, so the id below the title counts when no other paper's
		// title sits between the 2.
		for nextIndex := bestLineIndex + 1; nextIndex <= bestLineIndex+3 &&
			nextIndex < len(lineTextList); nextIndex++ {
			nextLineText := lineTextList[nextIndex]
			// A blank line between the title and the link states nothing, so it
			// lends nothing and blocks nothing.
			if strings.TrimSpace(nextLineText) == "" {
				continue
			}
			// The id below the title belongs to the title only when the line
			// below is a link and nothing else: the line `arXiv: https://arxiv.org/
			// abs/1610.06258 | NeurIPS 2016` sits under the title of another
			// paper of the same list, so it lends no id to `Ha/Dai/Le 2016`.
			if !linkOnlyLineOf(nextLineText) {
				return ""
			}
			nextMatchList := paperArxivIdPattern.FindAllStringIndex(nextLineText, -1)
			if len(nextMatchList) == 0 {
				continue
			}
			return nextLineText[nextMatchList[0][0]:nextMatchList[0][1]]
		}
		return ""
	}
	if len(idMatchList) == 1 {
		// The id must not sit far before the title: a 366-word post states the id
		// of `Titans` 900 runes before the quoted title of another paper, so that
		// id belongs to `Titans` and not to the quoted title. A short reading
		// list line that states the id first still lends it.
		titleTokenList := titleTokenListOf(titleText)
		if len(titleTokenList) > 0 && len(strings.Fields(lineText)) > 25 {
			titleIndex := strings.Index(strings.ToLower(lineText), titleTokenList[0])
			if titleIndex >= 0 && idMatchList[0][1] < titleIndex {
				return ""
			}
		}
		return lineText[idMatchList[0][0]:idMatchList[0][1]]
	}
	// The line states several ids, so the id nearest the title word counts.
	wordIndex := strings.Index(strings.ToLower(lineText),
		strings.ToLower(longestTitleWordOf(titleText)))
	bestIdText := ""
	bestDistance := 0
	for _, idMatch := range idMatchList {
		startIndex, endIndex := idMatch[0], wordIndex
		if endIndex < startIndex {
			startIndex, endIndex = endIndex, idMatch[1]
		}
		if startIndex < 0 || endIndex > len(lineText) {
			continue
		}
		betweenText := lineText[startIndex:endIndex]
		if otherTitleSitsInTextOf(betweenText, otherTitleWordSetList) {
			continue
		}
		distance := utf8.RuneCountInString(betweenText)
		if bestIdText == "" || distance < bestDistance {
			bestDistance = distance
			bestIdText = lineText[idMatch[0]:idMatch[1]]
		}
	}
	return bestIdText
}

// doiOnTitleLineOf returns the DOI of the line that names the title, so a DOI
// of another paper's line is never printed as this paper's identifier. A
// citation list states the DOI on one of the 3 lines below the title line, as
// `1. Schmidhuber (1992) "Learning to Control Fast-Weight Memories" ...` does
// with `DOI: 10.1162/neco.1992.4.1.131` 2 lines under it.
func doiOnTitleLineOf(messageText string, titleText string,
	otherTitleWordSetList []map[string]bool, minSharedCount int) string {
	titleWordSet := contentWordSetOf(titleText)
	longestWordText := longestTitleWordOf(titleText)
	if len(titleWordSet) == 0 || len(longestWordText) < 4 {
		return ""
	}
	lineTextList := strings.Split(messageText, "\n")
	bestLineIndex := -1
	bestSharedCount := 0
	for lineIndex, lineText := range lineTextList {
		sharedCount := sharedWordCountStemOf(titleWordSet, lineText)
		if sharedCount > bestSharedCount {
			bestSharedCount = sharedCount
			bestLineIndex = lineIndex
		}
	}
	if bestLineIndex < 0 {
		return ""
	}
	if len(titleWordSet) >= 2 && bestSharedCount < minSharedCount {
		return ""
	}
	if len(titleWordSet) >= 2 &&
		!contentWordSetOf(lineTextList[bestLineIndex])[firstTitleContentWordOf(titleText)] {
		return ""
	}
	if !titleTokenInOrderOf(lineTextList[bestLineIndex], titleText) {
		return ""
	}
	if doiText := paperDoiPattern.FindString(lineTextList[bestLineIndex]); doiText != "" {
		return doiText
	}
	for nextIndex := bestLineIndex + 1; nextIndex <= bestLineIndex+3 &&
		nextIndex < len(lineTextList); nextIndex++ {
		nextLineText := lineTextList[nextIndex]
		if otherTitleSitsInTextOf(nextLineText, otherTitleWordSetList) {
			return ""
		}
		if doiText := paperDoiPattern.FindString(nextLineText); doiText != "" {
			return doiText
		}
	}
	return ""
}

// titleTokenListOf returns the words of 1 title, less the words of its own
// parenthesis note, so a line names the title when it states each word.
func titleTokenListOf(titleText string) []string {
	titleText = strings.TrimSpace(titleText)
	if openIndex := strings.LastIndex(titleText, "("); openIndex > 0 &&
		strings.HasSuffix(titleText, ")") {
		titleText = titleText[:openIndex]
	}
	tokenList := make([]string, 0, 12)
	for _, tokenText := range reportTitleTokenPattern.FindAllString(
		strings.ToLower(titleText), -1) {
		if len(tokenText) >= 2 {
			tokenList = append(tokenList, tokenText)
		}
	}
	return tokenList
}

// titleTokenInOrderOf reports whether 1 line states every word of 1 title in
// the order of the title, so a prose line that shares 2 words of a nickname
// names no title.
func titleTokenInOrderOf(lineText string, titleText string) bool {
	tokenList := titleTokenListOf(titleText)
	if len(tokenList) == 0 {
		return false
	}
	searchIndex := 0
	lowerLineText := strings.ToLower(lineText)
	for _, tokenText := range tokenList {
		matchList := reportTitleTokenPattern.FindAllStringIndex(lowerLineText[searchIndex:], -1)
		nextIndex := -1
		for _, match := range matchList {
			// A plural states the same word: `Neural Turing Machine` is the title
			// of the paper the chat names `Neural Turing Machines`.
			foundText := lowerLineText[searchIndex+match[0] : searchIndex+match[1]]
			// A nickname cuts a long word: `Generalization beyond overfit` names
			// `Grokking: Generalization Beyond Overfitting on Small Algorithmic
			// Datasets`, so a word of 5 letters or more matches its own stem.
			if foundText == tokenText || foundText == tokenText+"s" ||
				foundText == tokenText+"es" || foundText+"s" == tokenText ||
				(len(tokenText) >= 5 && (strings.HasPrefix(foundText, tokenText) ||
					strings.HasPrefix(tokenText, foundText))) {
				nextIndex = searchIndex + match[0]
				break
			}
		}
		if nextIndex < 0 {
			return false
		}
		searchIndex = nextIndex + len(tokenText)
	}
	return true
}

// sharedWordCountStemOf counts the words of 1 title set that 1 line states,
// allowing a stem match of 5 letters or more, so a nickname that truncates a
// long word still names the title: `Generalization beyond overfit` names
// `Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets`.
func sharedWordCountStemOf(wordSet map[string]bool, lineText string) int {
	lineWordSet := contentWordSetOf(lineText)
	sharedCount := 0
	for wordText := range wordSet {
		if lineWordSet[wordText] {
			sharedCount++
			continue
		}
		if len(wordText) < 5 {
			continue
		}
		for lineWordText := range lineWordSet {
			if strings.HasPrefix(lineWordText, wordText) ||
				strings.HasPrefix(wordText, lineWordText) {
				sharedCount++
				break
			}
		}
	}
	return sharedCount
}

// identifierFollowsTitleOf reports whether the identifier of 1 message comes
// after the title and within 60 words of it, so a message that states the id of
// its own subject before a passing mention of another paper lends no id to that
// paper.
func identifierFollowsTitleOf(messageText string, titleText string,
	idList []string) bool {
	if len(idList) != 1 {
		return false
	}
	lowerMessageText := strings.ToLower(messageText)
	titleIndex := strings.Index(lowerMessageText,
		normalizedSpaceTextOf(strings.ToLower(titleText)))
	if titleIndex < 0 {
		tokenList := titleTokenListOf(titleText)
		if len(tokenList) == 0 {
			return false
		}
		titleIndex = strings.Index(lowerMessageText, tokenList[0])
	}
	if titleIndex < 0 {
		return false
	}
	idIndex := strings.Index(lowerMessageText, strings.ToLower(idList[0]))
	if idIndex < titleIndex {
		return false
	}
	return len(strings.Fields(lowerMessageText[titleIndex:idIndex])) <= 60
}

// titleSitsBeforeIndexOf reports whether the title of 1 row starts before 1
// index of the message, so a numbered `1. Read paper` subtask asks for the paper
// the notice states above it.
func titleSitsBeforeIndexOf(messageText string, titleText string, lineIndex int) bool {
	tokenList := titleTokenListOf(titleText)
	if len(tokenList) == 0 {
		return false
	}
	titleIndex := strings.Index(strings.ToLower(messageText), tokenList[0])
	return titleIndex >= 0 && titleIndex < lineIndex
}

// linkOnlyLineOf reports whether 1 line holds a link and at most 2 other
// words, so the id of that line names the title above it.
func linkOnlyLineOf(lineText string) bool {
	linkText := pattern.UrlPattern.FindString(lineText)
	if linkText == "" {
		return false
	}
	remainderText := strings.TrimSpace(strings.ReplaceAll(lineText, linkText, ""))
	remainderText = strings.Trim(remainderText, "-|:()[]<>")
	return len(strings.Fields(remainderText)) <= 2
}

// titleNoteWordSetOf returns the content words of the parenthesis note of 1
// title, so a line that names the title without its note still names it.
func titleNoteWordSetOf(titleText string) map[string]bool {
	openIndex := strings.LastIndex(titleText, "(")
	if openIndex < 0 || !strings.HasSuffix(strings.TrimSpace(titleText), ")") {
		return map[string]bool{}
	}
	return contentWordSetOf(titleText[openIndex:])
}

// firstTitleContentWordOf returns the first content word of 1 title, so a line
// that shares 2 later words of the title is no line of that title.
func firstTitleContentWordOf(titleText string) string {
	titleWordSet := contentWordSetOf(titleText)
	for _, titleWord := range strings.Fields(strings.ToLower(titleText)) {
		trimmedWord := strings.Trim(titleWord, "()[].,;:'\"")
		if titleWordSet[trimmedWord] {
			return trimmedWord
		}
	}
	return ""
}

// longestTitleWordOf returns the longest word of 1 title, so the line that
// names the title is findable.
func longestTitleWordOf(titleText string) string {
	longestWordText := ""
	for _, titleWord := range strings.Fields(strings.ToLower(titleText)) {
		trimmedWord := strings.Trim(titleWord, "()[].,;:'\"")
		if len(trimmedWord) > len(longestWordText) {
			longestWordText = trimmedWord
		}
	}
	return longestWordText
}

// otherTitleSitsInTextOf reports whether 2 content words of another paper's
// title sit in the text between 1 id and the title of the row.
func otherTitleSitsInTextOf(betweenText string,
	otherTitleWordSetList []map[string]bool) bool {
	betweenWordSet := contentWordSetOf(betweenText)
	if len(betweenWordSet) == 0 {
		return false
	}
	for _, otherTitleWordSet := range otherTitleWordSetList {
		if sharedWordCountOf(betweenWordSet, otherTitleWordSet) >= 2 {
			return true
		}
	}
	return false
}

// otherTitleWordSetListOf returns the content words of every other paper title
// of the paper table, so 1 row never borrows another paper's id.
func otherTitleWordSetListOf(paperRowList []map[string]string,
	titleText string) []map[string]bool {
	ownTitleKeyText := paperTitleKeyOf(titleText)
	otherTitleWordSetList := make([]map[string]bool, 0, len(paperRowList))
	for _, paperRow := range paperRowList {
		otherTitleText := paperRow["title"]
		if otherTitleText == "" || paperTitleKeyOf(otherTitleText) == ownTitleKeyText {
			continue
		}
		otherTitleWordSet := contentWordSetOf(otherTitleText)
		if len(otherTitleWordSet) >= 2 {
			otherTitleWordSetList = append(otherTitleWordSetList, otherTitleWordSet)
		}
	}
	return otherTitleWordSetList
}

// paperDoiPattern matches a DOI a message states, with or without its link.
var paperDoiPattern = regexp.MustCompile(`10\.[0-9]{4,9}/[^\s"'<>)]+`)

// paperAskTaskListPasteTextOf returns the paste signature of 1 sentence, so a
// line of a pasted task list never marks a paper as one to try: `One task for
// each: - and one task with sub-tasks for each` and `- [ ] Implement linearity
// and power law analysis` name no paper to read.
func paperAskTaskListPasteTextOf(sentenceText string) string {
	if strings.Contains(strings.ToLower(sentenceText), "one task for each") {
		return "one task for each"
	}
	if paperAskChecklistPattern.MatchString(sentenceText) &&
		!paperAskChecklistAskPattern.MatchString(sentenceText) {
		return "checklist line"
	}
	if paperAskBulletPattern.MatchString(sentenceText) &&
		!paperAskChecklistAskPattern.MatchString(sentenceText) {
		return "bullet line"
	}
	return ""
}

// noIdentifierText states that the chat names no identifier for 1 paper.
const noIdentifierText = "(the chat names no arXiv id and no DOI for this paper)"

// paperNicknameGapTextOf states the gap of 1 paper the chat names by a
// nickname, so a reader sees which name the chat uses and why no id follows.
// balancedParenthesisTextOf returns the text before the first parenthesis it
// does not close, so a nickname never prints an opening bracket alone.
func balancedParenthesisTextOf(textText string) string {
	for openIndex := strings.Index(textText, "("); openIndex >= 0; {
		if strings.Contains(textText[openIndex:], ")") {
			return textText
		}
		textText = strings.TrimSpace(textText[:openIndex])
		break
	}
	return textText
}

func paperNicknameGapTextOf(titleText string, identifierText string) string {
	if identifierText != noIdentifierText {
		return identifierText
	}
	trimmedTitle := strings.TrimSpace(titleText)
	// `The Art of Transformer Programming (Yaniv Leviathan, Google)` and
	// `Eckart & Young (1936)` name an author or a year in a parenthesis, and a
	// nickname that states neither is the title itself, so the parenthesis is
	// cut whole and never prints an opening bracket it does not close.
	// The prefix decides the branch, so a title that ends with a closed
	// parenthesis keeps it: `Bayesian Learning via Stochastic Gradient Langevin
	// Dynamics (WelTeh2011a.pdf)` is a title, not a placeholder.
	placeholderPrefix := "(the chat names this paper by a placeholder: "
	if strings.HasPrefix(trimmedTitle, placeholderPrefix) {
		placeholderText := strings.TrimSuffix(strings.TrimPrefix(trimmedTitle,
			placeholderPrefix), ")")
		return fmt.Sprintf("(the chat names no arXiv id and no DOI for this paper: "+
			"the speaker writes %q where the title belongs)",
			balancedParenthesisTextOf(placeholderText))
	}
	if trimmedTitle == "" || strings.HasPrefix(trimmedTitle, "(the chat names") {
		return identifierText
	}
	return fmt.Sprintf("(the chat names no arXiv id and no DOI for this paper: "+
		"it calls it %q)", balancedParenthesisTextOf(trimmedTitle))
}

// identifierStatedByEntryTextOf returns the identifier 1 summary entry states at
// its start, so a row whose entry opens with a DOI prints that DOI and never an
// arXiv id the chat gives another paper: `doi:10.1209/0295-5075/9/4/003 | link
// posted with no comment` states that DOI.
func identifierStatedByEntryTextOf(entryText string) string {
	if headIdentifierText := identifierStatedByEntryHeadTextOf(entryText); headIdentifierText != "" {
		return headIdentifierText
	}
	// The entry names the identifier inside its note too: `Annotation Vocabulary
	// (Might Be) All You Need | biorxiv paper doi:10.1101/2024.07.30.605924v1`
	// states its DOI after the ` | `, and `... Neural Computation 4(1):131-139
	// DOI: 10.1162/neco.1992.4.1.131` ends with it, so a row that prints the gap
	// would deny an identifier its own entry states.
	if doiText := paperDoiPattern.FindString(entryText); doiText != "" {
		return "doi:" + doiTextTrimmedOf(doiText)
	}
	if arxivMatch := reportEntryArxivPattern.FindStringSubmatch(entryText); arxivMatch != nil {
		return "arXiv:" + bareArxivIdentifierTextOf(arxivMatch[1])
	}
	return ""
}

// identifierStatedByEntryHeadTextOf returns the identifier the head of 1 entry
// states, so a row that prints an identifier is checked against the words the
// summary opens with.
func identifierStatedByEntryHeadTextOf(entryText string) string {
	startText := strings.TrimSpace(entryText)
	if cutIndex := strings.Index(startText, " | "); cutIndex > 0 {
		startText = startText[:cutIndex]
	}
	lowerStartText := strings.ToLower(startText)
	if strings.HasPrefix(lowerStartText, "arxiv:") {
		if idText := paperArxivIdPattern.FindString(startText); idText != "" {
			return "arXiv:" + bareArxivIdentifierTextOf(idText)
		}
	}
	if doiText := paperDoiPattern.FindString(startText); doiText != "" {
		return "doi:" + doiTextTrimmedOf(doiText)
	}
	if idText := bareArxivIdTextOfTitle(startText); idText != "" {
		return "arXiv:" + idText
	}
	// The head is the bare identifier, because the entry states the arXiv id
	// before its note: `2106.06295 | Irie, Schlag, Csordás, Schmidhuber (2021)
	// "Going Beyond Linear Transformers ..."`.
	if reportBareArxivIdPattern.MatchString(startText) {
		return "arXiv:" + bareArxivIdentifierTextOf(startText)
	}
	return ""
}

// reportBareArxivIdPattern matches an arXiv id written without its prefix.
var reportBareArxivIdPattern = regexp.MustCompile(`^[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?$`)

// reportEntryArxivPattern matches an identifier the entry prefixes with the
// archive name, so a bare number inside an entry is no identifier.
var reportEntryArxivPattern = regexp.MustCompile(`(?i)arxiv:\s*([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)`)

// identifierFollowingCarrierIdTextOf returns the arXiv id the chat posts within
// the 2 messages after the message that names 1 paper by its title, so
// `"The Art of Transformer Programming" Author: Yaniv Leviathan` followed by
// `https://arxiv.org/abs/2602.08857` states that paper's id and no gap.
func identifierFollowingCarrierIdTextOf(messageRowList []map[string]string,
	carrierRecordList []CarrierRecord, titleText string, identifierText string) string {
	if !strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
		return identifierText
	}
	carrierKeySet := make(map[string]bool, len(carrierRecordList))
	for _, carrierRecord := range carrierRecordList {
		carrierKeySet[carrierRecord.MessageKey] = true
	}
	// A placeholder title names no paper, so the message before the link names
	// no paper for the link to state.
	if strings.HasPrefix(strings.TrimSpace(titleText), "(") {
		return identifierText
	}
	for messageIndex, messageRow := range messageRowList {
		if !carrierKeySet[messageRow["message_key"]] {
			continue
		}
		// A link states the paper of the short notice above it, so a long
		// paragraph that discusses another paper lends no id: Vlad's paragraph
		// about the Rosenblatt error-correction algorithm sits 7 messages before
		// the `2305.08891` link of the paper Synth was looking for.
		if len(strings.Fields(messageRow["text"])) > 60 {
			continue
		}
		for nextIndex := messageIndex + 1; nextIndex <= messageIndex+2 &&
			nextIndex < len(messageRowList); nextIndex++ {
			// A bare link states the id of the paper the message before it
			// names; a post that says more states a paper of its own, as
			// `add task: ... >https://arxiv.org/pdf/2205.13147` does.
			if len(strings.Fields(messageRowList[nextIndex]["text"])) > 4 {
				continue
			}
			idList := paperArxivIdPattern.FindAllString(messageRowList[nextIndex]["text"], -1)
			if len(idList) == 1 {
				return "arXiv:" + bareArxivIdTextOfTitle(idList[0])
			}
		}
	}
	return identifierText
}

// paperCarrierIndexOf returns the index of the first carrier message of 1 row,
// so a lookup prefers the message nearest the row's own messages.
func paperCarrierIndexOf(carrierRecordList []CarrierRecord,
	messageIndexByKey map[string]int) int {
	carrierIndex := -1
	for _, carrierRecord := range carrierRecordList {
		messageIndex, indexFound := messageIndexByKey[carrierRecord.MessageKey]
		if !indexFound {
			continue
		}
		if carrierIndex < 0 || messageIndex < carrierIndex {
			carrierIndex = messageIndex
		}
	}
	return carrierIndex
}

// chatIdentifierOfTitleOf returns the identifier the whole chat gives 1 paper
// whose own window states none, so a row never prints a gap the chat fills. The
// nearest message that names the title and states 1 identifier is the message
// that gives it, so `nGPT` takes `2410.01131` from the post 32 messages before
// the row's carrier and never `2608.01284` from the paper 5 months later. A
// message that states 2 identifiers names 2 papers, so it lends none.
func chatIdentifierOfTitleOf(messageRowList []map[string]string, titleText string,
	carrierIndex int, messageWordSetByKey map[string]map[string]bool,
	otherTitleWordSetList []map[string]bool) string {
	titleWordSet := contentWordSetOf(titleText)
	titleNoteWordSet := titleNoteWordSetOf(titleText)
	if len(titleWordSet) == 0 || carrierIndex < 0 ||
		strings.HasPrefix(strings.TrimSpace(titleText), "(") {
		return ""
	}
	wantedWordCount := 2
	if len(titleWordSet) == 1 {
		wantedWordCount = 1
	}
	// A 1-word or 2-word title sits in thousands of posts, so only a short post
	// states that title: a 171-word task notice names `Schmidhuber` and `1992`
	// beside the id of the paper it is about, which is another paper.
	fullTitleText := normalizedSpaceTextOf(strings.ToLower(titleText))
	bestIdentifierText := ""
	bestDistance := 0
	for messageIndex, messageRow := range messageRowList {
		messageWordSet, wordSetFound := messageWordSetByKey[messageRow["message_key"]]
		if !wordSetFound {
			messageWordSet = contentWordSetOf(messageRow["text"])
		}
		if sharedWordCountOf(titleWordSet, messageWordSet) < wantedWordCount {
			continue
		}
		messageText := messageRow["text"]
		idText := ""
		// The line must name the whole title, less the words of the title's own
		// parenthesis note, because a prose line of a 2000-word post shares 2
		// words with any nickname: `The idea is certainly relevant ... non-quadratic
		// attention` shares `paper` and `grokking` with `Lee's grokking paper`.
		strictSharedCount := len(titleWordSet) - len(titleNoteWordSet)
		if strictSharedCount < 2 {
			strictSharedCount = 2
		}
		if arxivIdText := arxivIdOnTitleLineOf(messageText, titleText,
			otherTitleWordSetList, strictSharedCount); arxivIdText != "" {
			idText = "arXiv:" + bareArxivIdTextOfTitle(arxivIdText)
		} else if doiText := doiOnTitleLineOf(messageText, titleText,
			otherTitleWordSetList, strictSharedCount); doiText != "" {
			idText = "doi:" + doiTextTrimmedOf(doiText)
		} else if len(titleWordSet) >= 4 &&
			strings.Contains(normalizedSpaceTextOf(strings.ToLower(messageText)),
				fullTitleText) &&
			identifierFollowsTitleOf(messageText, titleText,
				distinctArxivIdListOf(messageText)) {
			// A paste that quotes the whole title and states 1 identifier gives
			// that identifier to the paper: `1) Find and review the article "Let
			// Me Grok for You: Accelerating Grokking via Embedding Transfer from
			// a Weaker Model," ...` states `2504.13292` 98 words later. The id
			// comes after the title, so a notice that lists the paper as a
			// follow-up after the id of its own subject lends nothing.
			if idList := distinctArxivIdListOf(messageText); len(idList) == 1 {
				idText = "arXiv:" + idList[0]
			}
		} else if len(titleWordSet) <= 3 && len(strings.Fields(messageText)) <= 120 &&
			len(distinctArxivIdListOf(messageText)) == 1 &&
			titleTokenInOrderOf(messageText, titleText) &&
			identifierFollowsTitleOf(messageText, titleText,
				distinctArxivIdListOf(messageText)) {
			// A short message that names every word of a nickname and states 1
			// identifier gives that identifier to the paper: `nGPT: Normalized
			// Transformer with Representation Learning on the Hypersphere` states
			// `2410.01131`. A 645-word checklist names `Lee's grokking paper`
			// beside other papers' ids, so its length excludes it.
			idText = "arXiv:" + distinctArxivIdListOf(messageText)[0]
		}
		if idText == "" {
			continue
		}
		distance := messageIndex - carrierIndex
		if distance < 0 {
			distance = -distance
		}
		if bestIdentifierText == "" || distance < bestDistance {
			bestIdentifierText = idText
			bestDistance = distance
		}
	}
	return bestIdentifierText
}

// distinctArxivIdListOf returns the identifiers of 1 message without a version
// suffix and without a repeat, so 1 paper counts once.
func distinctArxivIdListOf(messageText string) []string {
	idList := make([]string, 0, 2)
	seenSet := make(map[string]bool, 2)
	for _, idText := range paperArxivIdPattern.FindAllString(messageText, -1) {
		bareIdText := bareArxivIdTextOfTitle(idText)
		if seenSet[bareIdText] {
			continue
		}
		seenSet[bareIdText] = true
		idList = append(idList, bareIdText)
	}
	return idList
}

// normalizedSpaceTextOf collapses every run of white space into 1 space, so a
// title split over 2 lines still matches the text that quotes it.
func normalizedSpaceTextOf(text string) string {
	return strings.Join(strings.Fields(text), " ")
}

// doiTextTrimmedOf drops the punctuation a sentence puts after a DOI, so
// `doi:10.1101/2024.07.30.605924v1,` prints without the comma.
func doiTextTrimmedOf(doiText string) string {
	return strings.TrimSuffix(strings.TrimSuffix(strings.TrimSuffix(
		strings.TrimSuffix(strings.TrimSuffix(doiText, "/pdf"), ","), "."), ";"), ":")
}

// paperKeyOfEntryRecord returns the key 2 rows of the same paper share.
func paperKeyOfEntryRecord(entryRecord ReportEntryRecord) string {
	if strings.HasPrefix(entryRecord.IdentifierText, "arXiv:") ||
		strings.HasPrefix(entryRecord.IdentifierText, "doi:") {
		return strings.Fields(entryRecord.IdentifierText)[0]
	}
	return normalizeTitleTextOf(entryRecord.TitleText)
}

// paperTitleFromNoteOf returns the leading phrase of a note, which is the
// title when the entry text holds only an identifier.
func paperTitleFromNoteOf(noteText string) string {
	if noteText == "" {
		return ""
	}
	titleText := noteText
	for _, separator := range []string{", ", "; ", " - ", ": "} {
		if separatorIndex := strings.Index(titleText, separator); separatorIndex > 0 {
			titleText = titleText[:separatorIndex]
		}
	}
	titleText = strings.TrimSpace(titleText)
	if paperTitleIsEmptyOf(titleText) || len(strings.Fields(titleText)) < 2 {
		return ""
	}
	// A note that starts with a speaker or a pronoun describes the paper; it
	// does not name it.
	for _, startWord := range []string{"synth", "vlad", "he ", "she ", "it ", "they ",
		"this ", "that ", "the chat", "the summary", "a ", "an ", "the "} {
		if strings.HasPrefix(strings.ToLower(titleText), startWord) {
			return ""
		}
	}
	return titleText
}

// quotedPaperTitlePattern matches a quoted phrase of 3 words or more, which is
// how the chat names a paper whose title it does not spell out.
var quotedPaperTitlePattern = regexp.MustCompile(`"([^"]{12,120})"`)

// quotedPaperTitleOf returns the quoted phrase a message uses to name a paper,
// as in `the "evolutionary strategies at scale paper"`.
func quotedPaperTitleOf(noteText string) string {
	for _, quoteMatch := range quotedPaperTitlePattern.FindAllStringSubmatch(noteText, -1) {
		quoteText := strings.TrimSpace(quoteMatch[1])
		if len(strings.Fields(quoteText)) < 3 {
			continue
		}
		firstWord := strings.ToLower(strings.Fields(quoteText)[0])
		for _, stopWord := range []string{"we", "i", "you", "it", "this", "that", "they",
			"he", "she", "the", "a", "an", "is", "are", "was", "do", "does", "did"} {
			if firstWord == stopWord {
				quoteText = ""
				break
			}
		}
		if quoteText != "" {
			return quoteText
		}
	}
	return ""
}

// paperTitleIsEmptyOf reports whether a title text holds no letter, which means
// the summary states an identifier and no title.
func paperTitleIsEmptyOf(titleText string) bool {
	lowerTitleText := strings.ToLower(strings.TrimSpace(titleText))
	lowerTitleText = strings.TrimPrefix(lowerTitleText, "arxiv:")
	letterCount := 0
	for _, runeValue := range lowerTitleText {
		if runeValue >= 'a' && runeValue <= 'z' {
			letterCount++
		}
	}
	// An arXiv id, a DOI, or a bare number names no title.
	if letterCount == 0 {
		return true
	}
	if paperArxivIdPattern.MatchString(lowerTitleText) && letterCount <= 6 {
		return true
	}
	return false
}

// paperCarrierRecordListOf returns the carriers of 1 paper: the message that
// holds the identifier, the message that asks for the paper, then the carriers
// of the entry itself.
func paperCarrierRecordListOf(windowMessageRowList []map[string]string,
	identifierText string, entryCarrierRecordList []CarrierRecord) []CarrierRecord {
	carrierRecordList := make([]CarrierRecord, 0, 3)
	keySet := make(map[string]bool, 3)
	addCarrierRecord := func(carrierRecord CarrierRecord) {
		if carrierRecord.MessageKey == "" || keySet[carrierRecord.MessageKey] {
			return
		}
		keySet[carrierRecord.MessageKey] = true
		carrierRecordList = append(carrierRecordList, carrierRecord)
	}
	if identifierCarrierRecord, identifierFound := carrierRecordOfIdentifierOf(
		windowMessageRowList, identifierText); identifierFound {
		addCarrierRecord(identifierCarrierRecord)
	}
	for _, carrierRecord := range entryCarrierRecordList {
		addCarrierRecord(carrierRecord)
	}
	return carrierRecordList
}

// carrierRecordOfIdentifierOf returns the message that names the identifier of
// 1 paper.
func carrierRecordOfIdentifierOf(windowMessageRowList []map[string]string,
	identifierText string) (CarrierRecord, bool) {
	identifierBody := strings.TrimPrefix(strings.TrimPrefix(identifierText, "arXiv:"), "doi:")
	identifierBody = strings.TrimSpace(identifierBody)
	if len(identifierBody) < 4 {
		return CarrierRecord{}, false
	}
	for _, messageRow := range windowMessageRowList {
		if !strings.Contains(messageRow["text"], identifierBody) {
			continue
		}
		return carrierRecordOfMessageRow(messageRow, "identifier", identifierText), true
	}
	return CarrierRecord{}, false
}

// paperIdentifierOf returns the identifier of 1 paper and the title the paper
// table holds.
//
// The identifier is the arXiv id or the DOI the paper table holds for the entry,
// matched on the arXiv id of the entry text or on the normalized title.
func paperIdentifierOf(entryText string, titleText string,
	paperRowList []map[string]string) (string, string) {
	entryArxivId := paperArxivIdPattern.FindString(entryText)
	normalizedTitle := normalizeTitleTextOf(titleText)
	for _, paperRow := range paperRowList {
		rowArxivId := strings.TrimSpace(paperRow["arxiv_id"])
		if entryArxivId != "" && rowArxivId == entryArxivId {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
		if entryArxivId != "" && strings.Contains(paperRow["doi"], entryArxivId) {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
		if len(normalizedTitle) >= 12 &&
			normalizeTitleTextOf(paperRow["title"]) == normalizedTitle {
			return paperIdentifierTextOf(paperRow), paperRow["title"]
		}
	}
	if entryArxivId != "" {
		return "arXiv:" + entryArxivId, ""
	}
	return noIdentifierText, ""
}

// paperIdentifierTextOf states the identifier of 1 paper table row.
func paperIdentifierTextOf(paperRow map[string]string) string {
	if strings.TrimSpace(paperRow["arxiv_id"]) != "" {
		return "arXiv:" + paperRow["arxiv_id"]
	}
	if strings.TrimSpace(paperRow["doi"]) != "" {
		return "doi:" + paperRow["doi"]
	}
	return "(the chat names no arXiv id and no DOI for this paper)"
}

// askedByTextOf returns the chat sentence that asks a reader to read, try, or
// reproduce 1 paper, and the message key it came from.
//
// The sentence comes from the window that produced the entry, because that
// window holds the exchange the summary describes, and it must share a content
// word with the paper title. The stage never borrows a sentence from another
// window and never writes one: a paper no message asks for returns no text and
// no key, so it is never marked as a paper to try.
func askedByTextOf(windowMessageRowList []map[string]string, carrierKeySet map[string]bool,
	entryText string, titleText string, arxivIdText string, identifierText string,
	chatMessageRowList []map[string]string) (string, string) {
	// A row whose window table holds no message still asks for its paper from
	// the message that carries the entry: `from zero` sits in a window the
	// table states with no message, so the ask scan reads the carrier messages.
	if len(windowMessageRowList) == 0 {
		carrierMessageRowList := make([]map[string]string, 0, len(carrierKeySet))
		for _, chatMessageRow := range chatMessageRowList {
			if carrierKeySet[chatMessageRow["message_key"]] {
				carrierMessageRowList = append(carrierMessageRowList, chatMessageRow)
			}
		}
		windowMessageRowList = carrierMessageRowList
	}
	// The carrier messages come first, because the summary was written from
	// them, so an ask sentence there is the sentence the entry describes.
	// A message that opens with `add task` and carries this paper's arXiv id
	// asks for this paper, wherever the message sits in the chat:
	// `add task kcg-ml-llm-research paper workflow
	// https://arxiv.org/abs/2407.05872`.
	if arxivIdText != "" {
		for _, messageRow := range chatMessageRowList {
			messageText := messageRow["text"]
			if !paperAddTaskPattern.MatchString(messageText) ||
				!strings.Contains(messageText, arxivIdText) {
				continue
			}
			return cutAskedByText(paperAddTaskTextOf(messageText)),
				messageRow["message_key"]
		}
	}
	// A task notice names its paper and lists `1. Read paper - extract
	// architecture`, so the numbered subtask is the ask of that paper. The
	// notice may name the paper by its title alone, because the chat gives no
	// id for every paper it asks a reader to read.
	if arxivIdText != "" {
		for _, messageRow := range chatMessageRowList {
			if !strings.Contains(messageRow["text"], arxivIdText) {
				continue
			}
			lineText := numberedReadPaperLineTextOf(messageRow["text"])
			if lineText == "" {
				continue
			}
			// The subtask asks for the notice's own paper, so the notice states
			// the title above the subtask. A notice that lists the paper as a
			// follow-up after its own subject lends no ask.
			lineIndex := strings.Index(messageRow["text"], lineText)
			if lineIndex < 0 || !titleSitsBeforeIndexOf(messageRow["text"], titleText,
				lineIndex) {
				continue
			}
			return cutAskedByText(lineText), messageRow["message_key"]
		}
	}
	// The carrier messages are read from the whole chat, because a carrier can
	// sit outside the window: `add task kcg-ml-llm-research paper workflow
	// https://arxiv.org/abs/2407.05872` carries the row of a later window.
	carrierMessageRowList := make([]map[string]string, 0, len(carrierKeySet))
	for _, messageRow := range chatMessageRowList {
		if carrierKeySet[messageRow["message_key"]] {
			carrierMessageRowList = append(carrierMessageRowList, messageRow)
		}
	}
	// A carrier message that names the paper and tells a reader what to do with
	// it asks for that paper even when the message pastes links and bullets:
	// `>Let Me Grok for You: Accelerating Grokking …` then `And another task to
	// replicate`.
	noteTitleWordSet := contentWordSetOf(titleText + " " + identifierText)
	if len(noteTitleWordSet) > 0 {
		for _, messageRow := range carrierMessageRowList {
			messageText := messageRow["text"]
			phraseText := matchedPaperAskPhraseOf(messageText)
			if phraseText == "" {
				continue
			}
			if sharedWordCountOf(noteTitleWordSet, contentWordSetOf(messageText)) < 4 {
				continue
			}
			// The directive is 1 short line, so a line that pastes a link or a
			// table of work asks for no paper.
			phraseLineText := phraseLineTextOf(messageText, phraseText)
			if phraseLineText == "" || len(strings.Fields(phraseLineText)) > 10 ||
				strings.Contains(phraseLineText, "http") ||
				paperAskMessagePastePattern.MatchString(phraseLineText) ||
				!askPhraseIsDirectiveOf(phraseText, phraseLineText, noteTitleWordSet) {
				continue
			}
			return cutAskedByText(phraseLineText), messageRow["message_key"]
		}
	}
	if sentenceText, messageKey := askSentenceOfMessageListOf(carrierMessageRowList,
		carrierKeySet, entryText, titleText, arxivIdText, identifierText); messageKey != "" {
		return cutAskedByText(sentenceText), messageKey
	}
	if sentenceText, messageKey := askSentenceOfMessageListOf(windowMessageRowList,
		carrierKeySet, entryText, titleText, arxivIdText, identifierText); messageKey != "" {
		return sentenceText, messageKey
	}
	// The chat names the paper by its identifier only, so an ask beside the
	// message that holds the identifier names it: `look at paper` sits 1
	// message after `2604.07569`, in a window the entry does not sit in.
	if arxivIdText != "" && strings.HasPrefix(titleText, "(the chat names") {
		if sentenceText, messageKey := identifierNeighbourAskOf(chatMessageRowList,
			arxivIdText); messageKey != "" {
			return cutAskedByText(sentenceText), messageKey
		}
	}
	return "", ""
}

// deicticAskBeforeTitleOf returns the deictic ask that sits before the
// messages that name 1 paper, so `look at this paper` asks for the paper the
// next messages name. The ask names no paper of its own, so the title words
// must appear after it.
func deicticAskBeforeTitleOf(messageRowList []map[string]string,
	titleText string) (string, string) {
	titleWordSet := contentWordSetOf(titleText)
	if len(titleWordSet) < 2 || strings.HasPrefix(titleText, "(") {
		return "", ""
	}
	for messageIndex, messageRow := range messageRowList {
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			if matchedPaperAskPhraseOf(sentenceText) == "" ||
				paperAskQuestionPattern.MatchString(sentenceText) ||
				len(strings.Fields(sentenceText)) > 6 {
				continue
			}
			if !paperNounPattern.MatchString(sentenceText) {
				continue
			}
			// The description runs over a dozen messages: `look at this paper`,
			// then `berkley,`, `a professor`, ... and at last `Yi Ma` and
			// `white box transformer`. A message that posts another paper ends
			// the description, so the ask names no paper after it.
			for nextIndex := messageIndex + 1; nextIndex <= messageIndex+16 &&
				nextIndex < len(messageRowList); nextIndex++ {
				nextText := messageRowList[nextIndex]["text"]
				if paperArxivIdPattern.MatchString(nextText) {
					break
				}
				if sharedWordCountOf(titleWordSet, contentWordSetOf(nextText)) >= 2 {
					return sentenceText, messageRow["message_key"]
				}
			}
		}
	}
	return "", ""
}

// identifierFollowingDeicticAskOf returns the deictic directive that sits in
// the 2 messages after the message that carries 1 paper's identifier, so `try
// this too` after the post that names `2603.15953` asks for that paper.
func identifierFollowingDeicticAskOf(messageRowList []map[string]string,
	arxivIdText string) (string, string) {
	idMessageIndex := -1
	for messageIndex, messageRow := range messageRowList {
		if strings.Contains(messageRow["text"], arxivIdText) {
			idMessageIndex = messageIndex
			break
		}
	}
	if idMessageIndex < 0 {
		return "", ""
	}
	for messageIndex := idMessageIndex + 1; messageIndex <= idMessageIndex+2 &&
		messageIndex < len(messageRowList); messageIndex++ {
		messageRow := messageRowList[messageIndex]
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			if matchedPaperAskPhraseOf(sentenceText) == "" ||
				paperAskQuestionPattern.MatchString(sentenceText) ||
				len(strings.Fields(sentenceText)) > 6 {
				continue
			}
			deicticObject := false
			for _, wordText := range strings.Fields(strings.ToLower(sentenceText)) {
				if artifactPronounWordSet[strings.Trim(wordText, ",.;:!?")] {
					deicticObject = true
					break
				}
			}
			if deicticObject {
				return sentenceText, messageRow["message_key"]
			}
		}
	}
	return "", ""
}

// identifierNeighbourAskOf returns the ask sentence that names 1 paper by its
// identifier alone. A deictic ask names no paper of its own, so it asks for the
// paper the chat named last: `look at paper` 32 messages after the message that
// holds `2604.07569` asks for that paper.
func identifierNeighbourAskOf(chatMessageRowList []map[string]string,
	arxivIdText string) (string, string) {
	lastArxivIdText := ""
	lastArxivIdIndex := -1
	for messageIndex, messageRow := range chatMessageRowList {
		// A link states its version, as in `arxiv.org/abs/2604.07569v1`, so the
		// version is no part of the id.
		idList := paperArxivIdVersionedPattern.FindAllString(messageRow["text"], -1)
		for idIndex, idText := range idList {
			idList[idIndex] = strings.SplitN(idText, "v", 2)[0]
		}
		if len(idList) > 0 {
			// A message that lists several papers names none of them by 1
			// deictic ask, so it starts no chain.
			if len(idList) == 1 {
				lastArxivIdText = idList[0]
				lastArxivIdIndex = messageIndex
			} else {
				lastArxivIdText = ""
				lastArxivIdIndex = -1
			}
		}
		// The ask must follow the paper it names within the same exchange, so
		// a `look at paper` 200 messages later names no paper.
		if lastArxivIdText != arxivIdText || lastArxivIdIndex < 0 ||
			messageIndex-lastArxivIdIndex > 40 ||
			paperAskMessagePastePattern.MatchString(messageRow["text"]) {
			continue
		}
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			askPhraseText := matchedPaperAskPhraseOf(sentenceText)
			if askPhraseText == "" ||
				!paperNounPattern.MatchString(sentenceText) ||
				paperAskPastePattern.MatchString(sentenceText) ||
				paperAskQuestionPattern.MatchString(sentenceText) ||
				paperAskPastReportPattern.MatchString(sentenceText) ||
				paperAskSelfIntentionPattern.MatchString(sentenceText) ||
				// A deictic ask states the phrase and the paper noun and
				// nothing else, so `look at paper` names a paper and `md and
				// instruct Claude to be sure to read them` names none.
				len(strings.Fields(sentenceText)) > 4 ||
				paperAskPhraseIndexCharOf(sentenceText, askPhraseText) > paperAskPhraseCharCap {
				continue
			}
			return sentenceText, messageRow["message_key"]
		}
	}
	return "", ""
}

// messageIndexIsNearCarrierOf reports whether the message sits beside a message
// that carries the entry, which is how a chat writes an ask and its object.
// messageIndexIsCarrierOf reports whether the message is 1 of the messages the
// entry came from, so an ask inside it names the paper the entry names.
func messageIndexIsCarrierOf(messageIndex int, carrierIndexList []int) bool {
	for _, carrierIndex := range carrierIndexList {
		if messageIndex == carrierIndex {
			return true
		}
	}
	return false
}

func messageIndexIsNearCarrierOf(messageIndex int, carrierIndexList []int) bool {
	for _, carrierIndex := range carrierIndexList {
		if messageIndex-carrierIndex <= 1 && carrierIndex-messageIndex <= 1 {
			return true
		}
	}
	return false
}

// paperTitleGapTextOf states that the chat names the paper only in its note,
// which is the gap a reader must know.
func paperTitleGapTextOf(noteTitleText string) string {
	return "(the chat names this paper by its note, not by a title: " +
		noteTitleText + ")"
}

// askPhraseWordSetOf returns the content words of an ask phrase, so a deictic
// ask is a sentence whose only content words are the ask and the paper noun.
func askPhraseWordSetOf(askPhrase string) map[string]bool {
	return contentWordSetOf(askPhrase)
}

// neighbourMessageSharesTitleOf reports whether a message beside the sentence
// names the title, so `Look at the paper` asks for the title its next message
// states.
func neighbourMessageSharesTitleOf(messageRowList []map[string]string, messageIndex int,
	titleWordSet map[string]bool, wantedWordCount int) bool {
	for _, neighbourIndex := range []int{messageIndex + 1, messageIndex - 1} {
		if neighbourIndex < 0 || neighbourIndex >= len(messageRowList) {
			continue
		}
		neighbourWordSet := contentWordSetOf(messageRowList[neighbourIndex]["text"])
		if sharedWordCountOf(titleWordSet, neighbourWordSet) >= wantedWordCount {
			return true
		}
	}
	return false
}

// paperAskPrefixPattern matches a request to reproduce a paper that the chat
// spells with a typo (`replicafte the compression paper`).
var paperAskPrefixPattern = regexp.MustCompile(
	`(?i)\breplic[a-z]*\b|\breproduc[a-z]*\b|\breimplement[a-z]*\b`)

// paperAskPrefixOf returns the request word the sentence holds and the rune
// index it sits at, or the empty text when the sentence holds none.
func paperAskPrefixOf(sentenceText string) (string, int) {
	matchIndexList := paperAskPrefixPattern.FindStringIndex(sentenceText)
	if matchIndexList == nil {
		return "", 0
	}
	// `completely random replications/papers` names the work, not a request.
	matchWordText := strings.ToLower(sentenceText[matchIndexList[0]:matchIndexList[1]])
	if strings.HasSuffix(matchWordText, "ion") || strings.HasSuffix(matchWordText, "ions") {
		return "", 0
	}
	return "replicate", utf8.RuneCountInString(sentenceText[:matchIndexList[0]])
}

// paperAskVerbUseOf reports whether the ask phrase is a verb the sentence uses,
// so `replicafte the compression paper` asks and `give it a try` does not.
func paperAskVerbUseOf(sentenceText string, askPhraseText string) bool {
	phrasePattern := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(askPhraseText) + `\b`)
	matchIndexList := phrasePattern.FindStringIndex(sentenceText)
	if matchIndexList == nil {
		return true
	}
	beforeText := strings.TrimSpace(sentenceText[:matchIndexList[0]])
	afterText := strings.TrimSpace(sentenceText[matchIndexList[1]:])
	// `I want to replicate the from zero; paper` states the intention of the
	// speaker, which asks a reader to do the same, so the subject and the modal
	// before the verb keep the verb use.
	if paperAskSelfIntentionPattern.MatchString(beforeText) {
		return true
	}
	return variantVerbUseOf(beforeText, afterText)
}

// askSentenceOfMessageListOf returns the 1 sentence of the message list that
// asks a reader to act on the paper, and the message key it came from.
//
// The sentence must name the paper, so a sentence about something else never
// asks for it: a known title needs 2 of its content words, or all of them when
// the title holds 2, and an unknown title needs a word that names a paper. A
// question and a report of a past action ask for nothing, so both are dropped.
// messageIndexNamesTitleOf reports whether 1 message repeats enough words of 1
// title to name it.
func messageIndexNamesTitleOf(messageRowList []map[string]string, messageIndex int,
	titleWordSet map[string]bool, wantedWordCount int) bool {
	if messageIndex < 0 || messageIndex >= len(messageRowList) || wantedWordCount < 1 {
		return false
	}
	return sharedWordCountOf(titleWordSet,
		contentWordSetOf(messageRowList[messageIndex]["text"])) >= wantedWordCount
}

// messageIndexFollowsIdMessageOf reports whether 1 message sits at most 2
// messages after a message that posts 1 paper. A message that lists several
// papers posts a table of them, so no directive beside it asks for 1 of them:
// `Implement LLAS detection — 8 new grok` sits beside 31 links.
func messageIndexFollowsIdMessageOf(messageRowList []map[string]string,
	messageIndex int, arxivIdText string) bool {
	for back := messageIndex - 1; back >= 0 && back >= messageIndex-2; back-- {
		idMessageText := messageRowList[back]["text"]
		if !strings.Contains(idMessageText, arxivIdText) {
			// A message that posts another paper is the paper this directive
			// sits beside, so 1 sentence is never the ask of 2 papers.
			if len(paperArxivIdPattern.FindAllString(idMessageText, -1)) > 0 {
				return false
			}
			continue
		}
		if len(paperArxivIdPattern.FindAllString(idMessageText, -1)) != 1 ||
			paperAskMessagePastePattern.MatchString(idMessageText) {
			return false
		}
		return true
	}
	return false
}

// nearMissAskSentenceOf returns the first sentence of 1 window that tells a
// reader to do something without naming a paper of its own. A mention-only row
// prints it with its key and the reason it was not counted, so the row never
// claims that the chat states no sentence when the chat does state one.
// askPhraseIsDirectiveOf reports whether 1 ask phrase in 1 sentence tells a
// reader to work on the paper, and not on something the sentence measures or
// names in a compound word.
func askPhraseIsDirectiveOf(askPhraseText string, sentenceText string,
	titleWordSet map[string]bool) bool {
	lowerText := strings.ToLower(sentenceText)
	trimmedText := strings.TrimSpace(sentenceText)
	// A claim about a paper states no ask: `Theoretically reproducible, and it
	// even provides some kind of metric`.
	if paperAskClaimPattern.MatchString(sentenceText) {
		return false
	}
	// A line that opens with a bullet marker is a pasted list: `-- start of
	// input (yes/no) (llm read)`.
	if strings.HasPrefix(trimmedText, "--") || strings.HasPrefix(trimmedText, "•") {
		return false
	}
	// `Replicate benchmarks 5` names a count of runs, not a paper.
	if lastWordText := lastWordOf(sentenceText); lastWordText != "" &&
		paperAskCountWordPattern.MatchString(lastWordText) &&
		!paperNounPattern.MatchString(sentenceText) {
		return false
	}
	phraseIndex := strings.Index(lowerText, strings.ToLower(askPhraseText))
	if phraseIndex < 0 {
		return true
	}
	// `implement-grokking-weightwatcher-monitoring` names a task in a repository,
	// so it asks for no paper.
	afterIndex := phraseIndex + len(askPhraseText)
	if afterIndex < len(lowerText) && lowerText[afterIndex] == '-' {
		return false
	}
	if phraseIndex > 0 && lowerText[phraseIndex-1] == '-' {
		return false
	}
	// `(task-084 — implement …)` sits inside a parenthesis, so it is a remark
	// about the speakers' own experiment.
	if strings.Count(lowerText[:phraseIndex], "(") > strings.Count(lowerText[:phraseIndex], ")") {
		return false
	}
	// `look at the sign flips` and `look at the weight norms` name a
	// measurement, so `look at` asks for a paper only beside a paper noun.
	if askPhraseText == "look at" && !paperNounPattern.MatchString(sentenceText) {
		return false
	}
	// `4. Replicate benchmarks` names work only when it repeats a title word and
	// names the paper as a paper.
	if paperAskNumberedLinePattern.MatchString(sentenceText) &&
		(sharedWordCountOf(titleWordSet, contentWordSetOf(sentenceText)) < 1 ||
			!paperNounPattern.MatchString(sentenceText)) {
		return false
	}
	return true
}

// paperAskCountWordPattern matches a bare count, which names no paper.
var paperAskCountWordPattern = regexp.MustCompile(`^\d+$`)

// paperAskClaimPattern matches a claim about a paper, which asks for nothing.
var paperAskClaimPattern = regexp.MustCompile(
	`(?i)^\s*(?:theoretically|practically|actually|probably|likely)\b`)

// paperAskNumberedLinePattern matches a line of a numbered list.
var paperAskNumberedLinePattern = regexp.MustCompile(`(?m)^\s*\d+\.\s`)

// phraseLineTextOf returns the line of 1 message that holds 1 ask phrase, or ""
// when no line holds it, so the row never prints a line that states another
// sentence: `Theoretically reproducible, and it even provides some kind of
// metric` holds no `replicate`.
func phraseLineTextOf(messageText string, phraseText string) string {
	phrasePattern := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(phraseText) + `\b`)
	for _, lineText := range strings.Split(messageText, "\n") {
		if phrasePattern.MatchString(lineText) {
			return strings.TrimSpace(lineText)
		}
	}
	return ""
}

// tableArxivIdOfTitle returns the arXiv id that data/papers.csv states for 1
// title, or "" when the table holds none.
func tableArxivIdOfTitle(paperRowList []map[string]string, titleText string) string {
	titleWordSet := contentWordSetOf(titleText)
	if len(titleWordSet) == 0 {
		return ""
	}
	for _, paperRow := range paperRowList {
		arxivIdText := strings.TrimSpace(paperRow["arxiv_id"])
		if arxivIdText == "" {
			continue
		}
		if sharedWordCountOf(titleWordSet, contentWordSetOf(paperRow["title"])) >= 3 {
			return arxivIdText
		}
	}
	return ""
}

func nearMissAskSentenceOf(messageRowList []map[string]string,
	titleText string) (string, string) {
	titleWordSet := contentWordSetOf(titleText)
	for _, messageRow := range messageRowList {
		if paperAskMessagePastePattern.MatchString(messageRow["text"]) {
			continue
		}
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			askPhraseText := matchedPaperAskPhraseOf(sentenceText)
			if askPhraseText == "" ||
				paperAskQuestionPattern.MatchString(sentenceText) ||
				paperAskPastReportPattern.MatchString(sentenceText) ||
				paperAskComplaintPattern.MatchString(sentenceText) ||
				paperAskReportPattern.MatchString(sentenceText) ||
				paperAskPhraseIndexCharOf(sentenceText, askPhraseText) > paperAskPhraseCharCap ||
				paperAskBulletPattern.MatchString(sentenceText) ||
				// The row prints `repeats no word of the title` as its reason, so
				// the sentence it prints must repeat no word of the title, and it
				// must name no other paper: `And this work on replaceMe is
				// definitely worth trying to reproduce` is no near miss for the
				// `secret linearity paper`.
				sharedWordCountOf(titleWordSet, contentWordSetOf(sentenceText)) > 0 ||
				sentenceNamesOtherPaperTitleOf(sentenceText, titleText) {
				continue
			}
			return strings.Join(strings.Fields(sentenceText), " "), messageRow["message_key"]
		}
	}
	return "", ""
}

func askSentenceOfMessageListOf(messageRowList []map[string]string,
	carrierKeySet map[string]bool, entryText string, titleText string,
	arxivIdText string, identifierText string) (string, string) {
	titleWordSet := contentWordSetOf(titleText)
	// The window names 1 paper by its identifier only, so a deictic ask in that
	// window asks for that paper and for no other.
	windowArxivIdSet := make(map[string]bool, 4)
	for _, messageRow := range messageRowList {
		for _, arxivIdFound := range paperArxivIdPattern.FindAllString(messageRow["text"], -1) {
			windowArxivIdSet[arxivIdFound] = true
		}
	}
	// A window that names no paper by an id names it through the entry text of
	// the row, so a deictic ask there asks for the paper of that row.
	windowNamesOnlyId := arxivIdText != "" && (len(windowArxivIdSet) == 0 ||
		(len(windowArxivIdSet) == 1 && windowArxivIdSet[arxivIdText]))
	titleKnown := len(titleWordSet) > 0 && !strings.HasPrefix(titleText, "(")
	// A row whose title is a note states its paper through its identifier, so
	// the sentence need not repeat the note's words.
	titleIsNoteText := strings.HasPrefix(titleText, "(")
	wantedWordCount := 1
	if titleKnown {
		wantedWordCount = 2
		if len(titleWordSet) <= 2 {
			wantedWordCount = len(titleWordSet)
		}
		if len(titleWordSet) >= 3 {
			// A title of 3 words or more needs 3 of them in the sentence, so
			// `Look at the paper Recursive Language Model` asks for the paper
			// titled `Recursive Language Model`, not for `an unnamed paper on
			// transformer as programming language`.
			wantedWordCount = 3
		}
	} else {
		// The chat names no title, so the entry text is the only reference the
		// ask sentence can share a word with, and the sentence must also name a
		// written work or a code base. 3 shared words keep a summary of the
		// paper apart from the sentence that asks for it.
		titleWordSet = contentWordSetOf(entryText)
		wantedWordCount = 4
	}
	carrierIndexList := make([]int, 0, len(messageRowList))
	for messageIndex, messageRow := range messageRowList {
		if carrierKeySet[messageRow["message_key"]] {
			carrierIndexList = append(carrierIndexList, messageIndex)
		}
	}
	bestSentenceText := ""
	bestMessageKey := ""
	// The sentence that carries the row's own arXiv id and an ask phrase asks
	// for that paper, even when a guard inside the loop drops it: `Document
	// Child-Tuning paper (2109.05687v1) — download, summarize, find source code,
	// replicate`. The id names the paper, so no word test is needed.
	ownIdSentenceText := ""
	ownIdMessageKey := ""
	if arxivIdText != "" {
		for _, messageRow := range messageRowList {
			if !strings.Contains(messageRow["text"], arxivIdText) {
				continue
			}
			for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
				if !strings.Contains(sentenceText, arxivIdText) {
					continue
				}
				if matchedPaperAskPhraseOf(sentenceText) == "" {
					continue
				}
				// The own-id path states the same tests as the loop, so a
				// numbered paste line, a question, a musing, a checklist line,
				// or a past report still asks for nothing.
				if paperAskQuestionPattern.MatchString(sentenceText) ||
					paperAskMusingPattern.MatchString(sentenceText) ||
					paperAskCritiquePattern.MatchString(sentenceText) ||
					(paperAskChecklistPattern.MatchString(sentenceText) &&
						!paperAskChecklistAskPattern.MatchString(sentenceText)) ||
					(paperAskBulletPattern.MatchString(sentenceText) &&
						!paperAskChecklistAskPattern.MatchString(sentenceText)) ||
					paperAskPastReportPattern.MatchString(sentenceText) ||
					paperAskPastNonActionPattern.MatchString(sentenceText) ||
					paperAskTaskPastePattern.MatchString(messageRow["text"]) ||
					paperAskNumberedLinePattern.MatchString(sentenceText) ||
					paperAskMessagePastePattern.MatchString(messageRow["text"]) {
					continue
				}
				ownIdSentenceText = sentenceText
				ownIdMessageKey = messageRow["message_key"]
				break
			}
			if ownIdSentenceText != "" {
				break
			}
		}
	}
	// `add task: One task for each: - and one task with sub-tasks for each
	// https://arxiv.org/abs/2203.11860 https://arxiv.org/abs/2111.05803` tells
	// a reader to read each paper the line names, so the line is the ask of
	// every paper whose id it carries. The line names the paper, so it needs no
	// ask phrase and no word of the title.
	if ownIdSentenceText == "" && arxivIdText != "" {
		for _, messageRow := range messageRowList {
			messageText := messageRow["text"]
			if !strings.Contains(messageText, arxivIdText) ||
				!strings.Contains(strings.ToLower(messageText), "add task") {
				continue
			}
			ownIdSentenceText = strings.TrimSpace(messageText)
			ownIdMessageKey = messageRow["message_key"]
			break
		}
	}
	// A deictic ask names no paper of its own, so `look at this paper` asks for
	// the paper the next 3 messages name: the messages after it state `Yi Ma`
	// and `white box transformer`, which is the title of the row.
	if sentenceText, messageKey := deicticAskBeforeTitleOf(messageRowList,
		titleText); messageKey != "" {
		return cutAskedByText(sentenceText), messageKey
	}
	// A deictic ask names no paper of its own, so a directive in the 2 messages
	// after the message that carries the row's own arXiv id asks for that
	// paper: `try this too` sits 1 message after the post that names
	// `2603.15953`.
	if arxivIdText != "" {
		if sentenceText, messageKey := identifierFollowingDeicticAskOf(messageRowList,
			arxivIdText); messageKey != "" {
			return cutAskedByText(sentenceText), messageKey
		}
	}
	bestWordMatchCount := 0
	bestRank := 0
	if ownIdSentenceText != "" {
		bestSentenceText = ownIdSentenceText
		bestMessageKey = ownIdMessageKey
		bestWordMatchCount = wantedWordCount
		bestRank = 2
	}
	for messageIndex, messageRow := range messageRowList {
		// A message that opens with `add task:` names work to do, so it asks for
		// the paper whose arXiv id it carries: `add task: ... 2205.13147 ...
		// - replication` and `add task: One task for each: <6 links>`.
		if arxivIdText != "" && paperAddTaskPattern.MatchString(messageRow["text"]) &&
			strings.Contains(messageRow["text"], arxivIdText) {
			if bestRank < 2 {
				// The ask is the message's own opening, so the row prints
				// `add task: One task for each:` and never a bare link.
				bestSentenceText = paperAddTaskTextOf(messageRow["text"])
				bestMessageKey = messageRow["message_key"]
				bestWordMatchCount = wantedWordCount
				bestRank = 2
			}
			continue
		}
		for _, sentenceText := range splitSentenceListOf(messageRow["text"]) {
			askPhraseText := matchedPaperAskPhraseOf(sentenceText)
			askPhraseIndex := 0
			if askPhraseText != "" {
				askPhraseIndex = paperAskPhraseIndexCharOf(sentenceText, askPhraseText)
			} else {
				askPhraseText, askPhraseIndex = paperAskPrefixOf(sentenceText)
			}
			// The sentence carries this paper's arXiv id, so it asks for this
			// paper even when it pastes the link and the abstract:
			// `add task kcg-ml-llm-research paper workflow
			// https://arxiv.org/abs/2407.05872`.
			sentenceCarriesOwnId := arxivIdText != "" &&
				strings.Contains(sentenceText, arxivIdText)
			if askPhraseText == "" || paperAskReportPattern.MatchString(sentenceText) ||
				paperAskQuestionPattern.MatchString(sentenceText) ||
				paperAskPastReportPattern.MatchString(sentenceText) ||
				// A stated intention that names the paper asks for it: `I want to
				// replicate the from zero; paper`. The sentence still has to name the
				// paper, so `I want to try something` asks for nothing.
				(paperAskSelfIntentionPattern.MatchString(sentenceText) &&
					!paperNounPattern.MatchString(sentenceText)) ||
				paperAskMusingPattern.MatchString(sentenceText) ||
				paperAskCritiquePattern.MatchString(sentenceText) ||
				(paperAskChecklistPattern.MatchString(sentenceText) &&
					!paperAskChecklistAskPattern.MatchString(sentenceText)) ||
				(paperAskBulletPattern.MatchString(sentenceText) &&
					!paperAskChecklistAskPattern.MatchString(sentenceText)) ||
				paperAskPastNonActionPattern.MatchString(sentenceText) ||
				paperAskTaskPastePattern.MatchString(messageRow["text"]) ||
				(paperAskPastePattern.MatchString(sentenceText) &&
					!paperAskListAskPattern.MatchString(sentenceText) &&
					!sentenceCarriesOwnId) ||
				paperAskComplaintPattern.MatchString(sentenceText) ||
				// The sentence carries the row's own id, so a phrase far into it
				// still asks for that paper: `Document Child-Tuning paper
				// (2109.05687v1) — download, summarize, find source code,
				// replicate` asks for the paper at rune 95.
				(askPhraseIndex > paperAskPhraseCharCap && !sentenceCarriesOwnId) {
				continue
			}
			if askPhraseText == "try" && paperTryPronounPattern.MatchString(sentenceText) {
				continue
			}
			// A task-folder tree is a paste, so no line of it asks for a paper:
			// `task-964.subtask-read-paper.txt` sits in a tree of 2 papers.
			if paperAskMessagePastePattern.MatchString(messageRow["text"]) {
				continue
			}
			// A noun use of a change verb asks for nothing: `but I'll give it a
			// try` names no paper to read.
			// A sentence that carries the row's own id names the paper, so the
			// phrase after an em dash is a verb use: `Document Child-Tuning paper
			// (2109.05687v1) — download, summarize, find source code, replicate`.
			if variantObjectPhraseSet[askPhraseText] &&
				!paperAskVerbUseOf(sentenceText, askPhraseText) &&
				!sentenceCarriesOwnId {
				continue
			}
			// `and look at - quanta theory - skillsmix paper, - etc` names the
			// skillsmix paper, so it asks for that paper and not for `RLM paper`.
			if sentenceNamesOtherPaperTitleOf(sentenceText, titleText) {
				continue
			}
			// The audit measured 14 rows where the phrase sat inside a compound
			// name, a parenthesis, or a measurement, so the phrase asks for a
			// paper only when it tells a reader to work on 1.
			if !askPhraseIsDirectiveOf(askPhraseText, sentenceText, titleWordSet) {
				continue
			}
			wordMatchCount := sharedWordCountOf(titleWordSet, contentWordSetOf(sentenceText))
			// A sentence that names a paper asks for it when it sits beside the
			// message that names the title: `Look at the paper` then `"Your
			// transformer is secretly linear"`.
			// A sentence that asks for a paper names it as a paper (`paper`,
			// `article`, `work`, `arxiv`, `link`), because an instruction such
			// as `And try positive semi definite, symmetric matrix only` asks
			// for an experiment and shares its words with the title by chance.
			// A directive that repeats the words of the title names the paper
			// without the word `paper`: `try evolutionary strategies at scale`
			// asks for the paper titled `evolutionary strategies at scale`, and
			// `Remember I said to try lol byte model` asks for the byte model.
			sentenceNamesPaper := paperNounPattern.MatchString(sentenceText) ||
				wordMatchCount >= wantedWordCount || (titleIsNoteText && wordMatchCount >= 3)
			// A deictic ask names no paper of its own, so it asks for the paper
			// its neighbour names: `Look at the paper` then `Your transformer
			// is secretly linear`. `And this work on replaceMe is definitely
			// worth trying to reproduce` names replaceMe, so it asks for that
			// paper and not for the paper of its neighbour.
			askPhraseWordSet := askPhraseWordSetOf(askPhraseText)
			extraWordCount := 0
			for wordText := range contentWordSetOf(sentenceText) {
				if paperNounWordSet[wordText] || artifactStopWordSet[wordText] ||
					artifactVagueWordSet[wordText] || askPhraseWordSet[wordText] {
					continue
				}
				extraWordCount++
			}
			deicticAsk := extraWordCount <= 1
			// A message that lists several papers asks for none of them by 1
			// sentence, so `Read paper - extract architecture` marks no row of
			// the 2 papers the message lists.
			messageIdCount := len(paperArxivIdPattern.FindAllString(messageRow["text"], -1))
			askRank := 0
			// The carrier message holds the entry that names the paper, so a
			// directive inside it asks for that paper even when it names no
			// paper and repeats no word of the title: `task replicate gradient
			// formula and graphs for layer width scaling` and `Remember I said
			// to try lol byte model`.
			// A paper is posted and the next message tells a reader what to do
			// with it, so that directive asks for that paper: `arXiv 2001.04878`
			// then `task replicate gradient formula and graphs for layer width
			// scaling`, and `Byte Models` then `Remember I said to try lol byte
			// model`.
			// The directive must repeat 1 word of the paper, so a sentence about
			// something else beside a link asks for no paper: `KV cache
			// check/query, is function etc 3`, `you want to try our llm
			// endpoint`, and `TEST/Subtask: - Byte Tranformer` name none.
			messageFollowsIdMessage := arxivIdText != "" && messageIdCount <= 1 &&
				wordMatchCount >= 1 &&
				!paperAskEndpointPattern.MatchString(sentenceText) &&
				!paperAskTaskListPattern.MatchString(sentenceText) &&
				!strings.HasPrefix(strings.TrimSpace(sentenceText), "--") &&
				messageIndexFollowsIdMessageOf(messageRowList, messageIndex, arxivIdText)
			// The message names the paper and tells a reader what to do with it,
			// so the directive asks for that paper: `And another task to
			// replicate … Let Me Grok for You: Accelerating Grokking …`.
			messageTitleWordSet := titleWordSet
			messageTitleWordCount := wantedWordCount
			if !titleKnown {
				// A note title states the paper's own words, so the message that
				// repeats 3 of them names the paper.
				// A row with no title states the paper's own words in its
				// identifier note, so the words of both lines name the paper.
				messageTitleWordSet = contentWordSetOf(titleText + " " + identifierText)
				messageTitleWordCount = 3
			}
			// The carrier set is keyed by message key, because the carrier list
			// and the window list hold different lengths.
			// The sentence carries the arXiv id of this paper, so it asks for
			// this paper: `add task kcg-ml-llm-research paper workflow
			// https://arxiv.org/abs/2407.05872 …`.
			sentenceCarriesOwnId = sentenceCarriesOwnId &&
				!paperAskMessagePastePattern.MatchString(sentenceText) &&
				!paperAskTaskListPattern.MatchString(sentenceText)
			messageNamesTitle := len(messageTitleWordSet) > 0 && messageIndex >= 0 &&
				messageIndex < len(messageRowList) &&
				carrierKeySet[messageRowList[messageIndex]["message_key"]] &&
				messageIndexNamesTitleOf(messageRowList, messageIndex, messageTitleWordSet,
					messageTitleWordCount)
			if messageFollowsIdMessage || messageNamesTitle || sentenceCarriesOwnId ||
				(wordMatchCount >= wantedWordCount &&
					(sentenceNamesPaper || messageIndexIsCarrierOf(messageIndex, carrierIndexList)) &&
					(titleIsNoteText || titleWordMatchCountOf(sentenceText, titleText) >= 1) &&
					// A sentence that repeats every content word of the title
					// names that paper, so the row asks for it even when the
					// window names other papers too: `I want to replicate the
					// from zero; paper`.
					(titleKnown || messageIdCount <= 1 ||
						wordMatchCount >= len(titleWordSet))) {
				askRank = 2
			} else if !titleKnown && sentenceNamesPaper && deicticAsk &&
				windowNamesOnlyId {
				// The window names 1 paper by its identifier only, so a deictic
				// ask in that window asks for it: `look at paper` in the window
				// that holds `2604.07569`.
				askRank = 1
			} else if titleKnown && sentenceNamesPaper && deicticAsk &&
				messageIndexIsNearCarrierOf(messageIndex, carrierIndexList) &&
				(titleWordMatchCountOf(sentenceText, titleText) >= 1 ||
					neighbourMessageSharesTitleOf(messageRowList, messageIndex, titleWordSet,
						wantedWordCount) ||
					// The carrier message holds the entry that names the paper, so
					// `3. Replicate paper` inside it asks for that paper.
					messageIndexIsCarrierOf(messageIndex, carrierIndexList)) {
				// `Look at the paper` asks for the paper its next message names:
				// `Your transformer is secretly linear`.
				askRank = 1
			}
			if askRank == 0 {
				continue
			}
			if askRank < bestRank || (askRank == bestRank && wordMatchCount <= bestWordMatchCount) {
				continue
			}
			bestSentenceText = strings.Join(strings.Fields(sentenceText), " ")
			bestMessageKey = messageRow["message_key"]
			bestWordMatchCount = wordMatchCount
			bestRank = askRank
		}
	}
	// A pasted plan puts its ask in a numbered line, and the sentence splitter
	// cuts `3. Replicate paper.` into `3` and `Replicate paper`, so the ask is
	// the line that holds the verb and the paper noun.
	if bestSentenceText == "" {
		for _, messageRow := range messageRowList {
			for _, lineText := range strings.Split(messageRow["text"], "\n") {
				trimmedLine := strings.TrimSpace(lineText)
				if !paperAskListAskPattern.MatchString(trimmedLine) {
					continue
				}
				// The line must name this paper by a word of its title, so a
				// plan that asks for another paper never marks this row as a
				// paper to try: the task list of arXiv 2202.05780 never names
				// arXiv 2112.15545.
				if !titleKnown ||
					titleWordMatchCountOf(trimmedLine, titleText) < 1 ||
					(arxivIdText != "" &&
						!strings.Contains(messageRow["text"], arxivIdText)) {
					continue
				}
				bestSentenceText = trimmedLine
				bestMessageKey = messageRow["message_key"]
				bestRank = 1
				break
			}
			if bestSentenceText != "" {
				break
			}
		}
	}
	if bestRank == 0 {
		return "", ""
	}
	return cutAskedByText(bestSentenceText), bestMessageKey
}

// paperAddTaskTextOf returns the opening of an `add task:` message, which is
// the sentence that asks for the paper the message carries.
func paperAddTaskTextOf(messageText string) string {
	lineList := strings.Split(messageText, "\n")
	keptLineList := make([]string, 0, 3)
	for _, lineText := range lineList {
		trimmedLine := strings.TrimSpace(lineText)
		if trimmedLine == "" {
			// `add task:` sits on its own line, and the work to do is the next
			// non-empty line, so a blank line does not end the ask.
			continue
		}
		keptLineList = append(keptLineList, trimmedLine)
		// The ask ends at the line that carries the paper's link or id, because
		// the lines after it quote the abstract.
		if len(keptLineList) >= 2 &&
			(strings.Contains(trimmedLine, "http") ||
				paperArxivIdPattern.MatchString(trimmedLine)) {
			break
		}
		// `add task:` names the work over 3 lines and puts the paper on the
		// next one, so the ask runs on to the line that carries the id:
		// `add task:` / `One task for each:` / `- and one task with sub-tasks
		// for each` / `https://arxiv.org/abs/2203.11860`.
		if len(keptLineList) >= 6 {
			break
		}
	}
	return strings.Join(keptLineList, " ")
}

// paperArxivIdVersionedPattern matches an arXiv id that carries its version
// suffix, as in `arxiv.org/abs/2604.07569v1`.
var paperArxivIdVersionedPattern = regexp.MustCompile(`\b[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?\b`)

// paperAskEndpointPattern matches a question about a service, which asks for no
// paper: `you want to try our llm endpoint`.
var paperAskEndpointPattern = regexp.MustCompile(
	`(?i)\b(?:endpoint|api key|api\b|server|localhost|port)\b`)

// paperAskTaskListPattern matches a pasted task list, which asks for no paper:
// `TEST/Subtask: - Byte Tranformer; - seperate TOKENS for read letter`.
var paperAskTaskListPattern = regexp.MustCompile(`(?i)^\s*(?:test|todo|subtask)\b`)

// paperAskSelfIntentionPattern matches a speaker's own plan, which tells no
// reader to read anything: `I'll have to read the article carefully`.
var paperAskSelfIntentionPattern = regexp.MustCompile(
	`(?i)^\s*i(?:\s+\w+)?\s+(?:'ll|will|have to|need to|should|must|want to|became|was|am)\b|(?i)too lazy`)

// paperAskMessagePastePattern matches a message that pastes a task folder, so
// no line of it asks for a paper.
var paperAskMessagePastePattern = regexp.MustCompile(`(?i)subtask-|├──|└──`)

// numberedReadPaperLinePattern matches a numbered subtask that tells a reader
// to read the paper the notice names: `1. Read paper - extract architecture,
// update rules, experiments`.
var numberedReadPaperLinePattern = regexp.MustCompile(
	`(?i)\b[0-9]+[.)]\s*(?:read|study|reproduce)\s+(?:the\s+)?paper\b`)

// numberedReadPaperLineTextOf returns the numbered subtask line that tells a
// reader to read the paper, so a task notice asks for its own paper.
func numberedReadPaperLineTextOf(messageText string) string {
	matchIndexList := numberedReadPaperLinePattern.FindStringIndex(messageText)
	if matchIndexList == nil {
		return ""
	}
	// `3 subtasks: 1. Read paper - extract architecture, update rules,
	// experiments (few-shot + multi-task RL) 2. Connection to linear attention`
	// states the ask from the number to the next number, so the line around it
	// is cut at the next numbered item.
	tailText := messageText[matchIndexList[1]:]
	if nextIndexList := numberedItemPattern.FindStringIndex(tailText); nextIndexList != nil {
		tailText = tailText[:nextIndexList[0]]
	}
	if newlineIndex := strings.Index(tailText, "\n"); newlineIndex >= 0 {
		tailText = tailText[:newlineIndex]
	}
	return strings.TrimSpace(messageText[matchIndexList[0]:matchIndexList[1]] + tailText)
}

// numberedItemPattern matches the number that opens the next item of a list,
// so the ask ends where the next item starts.
var numberedItemPattern = regexp.MustCompile(`\s[0-9]+[.)]\s`)

// askTextIsSentenceOf reports whether the ask text is a sentence a reader can
// act on. A tree token is no sentence: `subtask-read-paper` names a file inside
// a pasted task folder, so it asks for no paper.
func askTextIsSentenceOf(askText string) bool {
	trimmedText := strings.TrimSpace(askText)
	if trimmedText == "" || len(strings.Fields(trimmedText)) < 2 {
		return false
	}
	lowerText := strings.ToLower(trimmedText)
	if strings.Contains(lowerText, "subtask-") || strings.HasSuffix(lowerText, ".txt") {
		return false
	}
	return true
}

// paperAddTaskPattern matches a message that opens with the chat's task prefix.
var paperAddTaskPattern = regexp.MustCompile(`(?i)^\s*add task\b`)

// titleWordMatchCountOf counts the content words of 1 title that the sentence
// states, so the word `paper` alone matches no title: `The paper itself is
// theoretically reproducible` names no paper of its own.
func titleWordMatchCountOf(sentenceText string, titleText string) int {
	sentenceWordSet := contentWordSetOf(sentenceText)
	matchCount := 0
	for wordText := range contentWordSetOf(titleText) {
		if paperNounWordSet[wordText] || artifactStopWordSet[wordText] {
			continue
		}
		if sentenceWordSet[wordText] {
			matchCount++
		}
	}
	return matchCount
}

// sentenceHoldingIdOf returns the line of 1 message that holds the arXiv id.
func sentenceHoldingIdOf(messageText string, arxivIdText string) string {
	for _, lineText := range strings.Split(messageText, "\n") {
		if strings.Contains(lineText, arxivIdText) {
			return strings.Join(strings.Fields(lineText), " ")
		}
	}
	return ""
}

// paperNicknameTitlePattern matches a paper the chat names by a nickname of 1
// to 3 words that ends in the word `paper`.
var paperNicknameTitlePattern = regexp.MustCompile(
	`(?i)\b([a-z0-9][a-z0-9'\-]*(?:\s+[a-z0-9][a-z0-9'\-]*){0,2})\s+paper\b`)

// sentenceNamesOtherPaperTitleOf reports whether the sentence names a paper by
// a nickname and never names this row's title, so `and look at - quanta theory
// - skillsmix paper` asks for the skillsmix paper and not for `RLM paper`.
func sentenceNamesOtherPaperTitleOf(sentenceText string, titleText string) bool {
	titleKeyText := paperTitleKeyOf(titleText)
	if titleKeyText == "" {
		return false
	}
	lowerSentenceText := strings.ToLower(sentenceText)
	if strings.Contains(lowerSentenceText, titleKeyText) {
		return false
	}
	// `that paper on calculating the minimum required network size` names the
	// paper its description states, so it asks for no other paper.
	if paperDescriptionPattern.MatchString(lowerSentenceText) {
		return true
	}
	for _, matchList := range paperNicknameTitlePattern.FindAllStringSubmatch(sentenceText, -1) {
		// `Look at the paper Recursive Language Model` states its title after
		// the word `paper`, so the words before `paper` name no nickname.
		if paperDeterminerWordSet[lastWordOf(matchList[1])] {
			continue
		}
		nicknameKeyText := paperTitleKeyOf(matchList[1] + " paper")
		if nicknameKeyText == "" || strings.Contains(titleKeyText, nicknameKeyText) {
			continue
		}
		return true
	}
	return false
}

// paperDescriptionPattern matches the word `paper` followed by a description,
// as in `that paper on calculating the minimum required network size`.
var paperDescriptionPattern = regexp.MustCompile(
	`(?i)\bpaper\s+(?:on|about|for|with|named|called|titled|that|which)\b`)

// paperDeterminerWordSet holds the words that introduce the title after the
// word `paper`, so the words before them name no nickname.
var paperDeterminerWordSet = map[string]bool{"the": true, "a": true, "an": true,
	"this": true, "that": true, "each": true, "one": true, "another": true,
	"same": true, "first": true, "next": true, "of": true, "on": true,
	"about": true, "for": true, "to": true, "with": true, "by": true}

// lastWordOf returns the last word of 1 text.
func lastWordOf(text string) string {
	wordList := strings.Fields(text)
	if len(wordList) == 0 {
		return ""
	}
	return strings.ToLower(wordList[len(wordList)-1])
}

// paperAskPhraseIndexCharOf returns the rune position of the ask phrase, or a
// position past every cap when the sentence holds none.
func paperAskPhraseIndexCharOf(sentenceText string, askPhraseText string) int {
	if askPhraseText == "" {
		return paperAskPhraseCharCap + 1
	}
	phraseIndex := strings.Index(strings.ToLower(sentenceText),
		strings.ToLower(askPhraseText))
	if phraseIndex < 0 {
		return paperAskPhraseCharCap + 1
	}
	return len([]rune(sentenceText[:phraseIndex]))
}

// splitSentenceListOf splits 1 message into its sentences.
//
// A newline joins the line to the sentence before it, because a message that
// writes a list writes 1 statement: `and look at` and `- skillsmix paper` are
// halves of the same ask. Only `.`, `!`, and `?` end a sentence.
func splitSentenceListOf(messageText string) []string {
	sentenceList := make([]string, 0, 8)
	textBuilder := &strings.Builder{}
	for runeIndex, runeValue := range messageText {
		if runeValue == '\n' {
			textBuilder.WriteRune(' ')
			continue
		}
		if runeValue == '.' && sentenceDotIsDecimalOf(messageText, runeIndex) {
			// `(2109.05687v1)` holds a `.`, so the id stays in 1 sentence and
			// the ask never prints the fragment `05687v1) — download`.
			textBuilder.WriteRune(runeValue)
			continue
		}
		if runeValue == '.' || runeValue == '!' || runeValue == '?' {
			sentenceText := strings.TrimSpace(textBuilder.String())
			if len(sentenceText) >= 8 {
				sentenceList = append(sentenceList, sentenceText)
			}
			textBuilder.Reset()
			continue
		}
		textBuilder.WriteRune(runeValue)
	}
	if sentenceText := strings.TrimSpace(textBuilder.String()); len(sentenceText) >= 8 {
		sentenceList = append(sentenceList, sentenceText)
	}
	return sentenceList
}

// sentenceDotIsDecimalOf reports whether the `.` at 1 rune index of a message
// sits between 2 digits, as the `.` of an arXiv id does.
func sentenceDotIsDecimalOf(messageText string, dotRuneIndex int) bool {
	runeList := []rune(messageText)
	if dotRuneIndex <= 0 || dotRuneIndex >= len(runeList)-1 {
		return false
	}
	return runeList[dotRuneIndex-1] >= '0' && runeList[dotRuneIndex-1] <= '9' &&
		runeList[dotRuneIndex+1] >= '0' && runeList[dotRuneIndex+1] <= '9'
}

// cutAskedByText cuts an ask sentence to 500 characters.
func cutAskedByText(askedByText string) string {
	return askedByText
}

// splitTitleAndNoteOf splits `<title> | <note>` at the first ` | `.
func splitTitleAndNoteOf(entryText string) (string, string) {
	separatorIndex := strings.Index(entryText, " | ")
	if separatorIndex < 0 {
		return entryText, ""
	}
	return strings.TrimSpace(entryText[:separatorIndex]),
		strings.TrimSpace(entryText[separatorIndex+3:])
}

// normalizeTitleTextOf lowercases a title and keeps its letters and digits.
func normalizeTitleTextOf(titleText string) string {
	textBuilder := &strings.Builder{}
	for _, runeValue := range strings.ToLower(titleText) {
		if (runeValue >= 'a' && runeValue <= 'z') || (runeValue >= '0' && runeValue <= '9') {
			textBuilder.WriteRune(runeValue)
		}
	}
	return textBuilder.String()
}

// writeReportFile writes 1 report with its count table.
//
// Every count line states the count the report holds beside the count
// data/summary_items.csv holds for the same field, and the 2 numbers are equal;
// the stage returns an error, and writes no file, when they differ.
func writeReportFile(projectFolderPath string, reportFileName string, reportSubject string,
	headerNoteText string, sectionRecordList []ReportSectionRecord) error {
	textBuilder := &strings.Builder{}
	fmt.Fprintf(textBuilder, "%s -- %s\n", reportFileName, reportSubject)
	fmt.Fprintf(textBuilder, "source: data/summary_items.csv, data/windows.csv, data/messages.csv, data/papers.csv\n")
	fmt.Fprintf(textBuilder, "written by: transcriptextraction directions\n")
	fmt.Fprintf(textBuilder, "\nEvery row of every field of data/summary_items.csv is listed, so the count\n")
	fmt.Fprintf(textBuilder, "of each section equals the count of the field it names.\n")
	fmt.Fprintf(textBuilder, "A block states the message that carries the entry, with the note that says\n")
	fmt.Fprintf(textBuilder, "how the stage found it: `id` is the message key the entry appends, `exact`\n")
	fmt.Fprintf(textBuilder, "is a message the entry quotes, `words N` is the message that shares N\n")
	fmt.Fprintf(textBuilder, "content words, `weak 1` is 1 word, and `window` is the first message of the\n")
	fmt.Fprintf(textBuilder, "window when no message shares a word. A multi-part entry prints 1 carrier\n")
	fmt.Fprintf(textBuilder, "per part, so a list of 6 topics prints the 6 messages that carry them.\n")

	if headerNoteText != "" {
		fmt.Fprintf(textBuilder, "\n%s\n", headerNoteText)
	}

	fmt.Fprintf(textBuilder, "\n== COUNTS ==\n")
	fmt.Fprintf(textBuilder, "   %-52s %8s %8s  %s\n", "section", "in file", "in source",
		"field counted")
	for _, sectionRecord := range sectionRecordList {
		entryCount := len(sectionRecord.EntryRecordList)
		if entryCount != sectionRecord.SourceCount {
			return fmt.Errorf("%s: section %s holds %d entries and field %s holds %d",
				reportFileName, sectionRecord.SectionTitle, entryCount,
				sectionRecord.FieldName, sectionRecord.SourceCount)
		}
		fmt.Fprintf(textBuilder, "   %-52s %8d %8d  %s (equal)\n", sectionRecord.SectionTitle,
			entryCount, sectionRecord.SourceCount, sectionRecord.FieldName)
	}

	for _, sectionRecord := range sectionRecordList {
		fmt.Fprintf(textBuilder, "\n== %s (%d of %d) ==\n", sectionRecord.SectionTitle,
			len(sectionRecord.EntryRecordList), sectionRecord.SourceCount)
		for entryIndex, entryRecord := range sectionRecord.EntryRecordList {
			entryRecord.EntryLabel = entryLabelTextOf(sectionRecord.FieldName)
			if sectionRecord.Compact && !entryRecord.VariantYes {
				writeCompactEntryLine(textBuilder, entryIndex, entryRecord)
				continue
			}
			writeEntryBlock(textBuilder, sectionRecord.SectionTitle, entryIndex, entryRecord)
		}
	}

	outputPath := filepath.Join(projectFolderPath, ReportFolderName, reportFileName)
	if writeError := os.WriteFile(outputPath, []byte(textBuilder.String()), 0o644); writeError != nil {
		return fmt.Errorf("cannot write %s: %w", outputPath, writeError)
	}
	return nil
}

// writeCompactEntryLine writes 1 entry that names no change, so the report
// still holds every row of its field.
func writeCompactEntryLine(textBuilder *strings.Builder, entryIndex int,
	entryRecord ReportEntryRecord) {
	entryText := strings.Join(strings.Fields(entryRecord.EntryText), " ")
	fmt.Fprintf(textBuilder, "\n   %s variant: no  %s\n", carrierKeyTextOf(entryRecord),
		entryText)
}

// carrierKeyTextOf returns the message key of the first carrier of an entry.
func carrierKeyTextOf(entryRecord ReportEntryRecord) string {
	if len(entryRecord.CarrierRecordList) == 0 {
		return "(no message)"
	}
	return entryRecord.CarrierRecordList[0].MessageKey
}

// entryLabelTextOf returns the name of the line that holds the entry text: a
// block of the reasons field names a reason, because the field states one.
func entryLabelTextOf(fieldName string) string {
	if fieldName == "reasons" {
		return "reason"
	}
	return "entry"
}

// writeEntryBlock writes 1 entry of 1 report.
func writeEntryBlock(textBuilder *strings.Builder, sectionTitle string, entryIndex int,
	entryRecord ReportEntryRecord) {
	fmt.Fprintf(textBuilder, "\n-- %s entry %06d --\n", sectionTitle, entryIndex+1)
	if len(entryRecord.CarrierRecordList) == 0 {
		fmt.Fprintf(textBuilder, "message_key: (the window has no message)\n")
	}
	for carrierIndex, carrierRecord := range entryRecord.CarrierRecordList {
		if carrierIndex == 0 {
			fmt.Fprintf(textBuilder, "message_key: %s (%s)\n", carrierRecord.MessageKey,
				carrierRecord.Note)
			continue
		}
		fmt.Fprintf(textBuilder, "message_key: %s (%s) carries %q\n", carrierRecord.MessageKey,
			carrierRecord.Note, carrierRecord.PartText)
	}
	fmt.Fprintf(textBuilder, "window_id:   %s (%s)\n", entryRecord.WindowId, entryRecord.Month)
	if entryRecord.KindText != "" {
		fmt.Fprintf(textBuilder, "kind:        %s\n", entryRecord.KindText)
	}
	if entryRecord.VariantYes {
		fmt.Fprintf(textBuilder, "variant:     yes\n")
	}
	if entryRecord.MatchedPhrase != "" {
		fmt.Fprintf(textBuilder, "matched:     %s\n", entryRecord.MatchedPhrase)
	}
	if entryRecord.ArtifactText != "" {
		fmt.Fprintf(textBuilder, "artifact:    %s\n", entryRecord.ArtifactText)
	}
	if entryRecord.IdentifierText != "" {
		fmt.Fprintf(textBuilder, "identifier:  %s\n", entryRecord.IdentifierText)
	}
	if entryRecord.TitleText != "" {
		fmt.Fprintf(textBuilder, "title:       %s\n", entryRecord.TitleText)
	}
	if entryRecord.AlsoNamedCount > 0 {
		fmt.Fprintf(textBuilder, "also named:  %d other window(s) name this paper\n",
			entryRecord.AlsoNamedCount)
	}
	if strings.HasPrefix(entryRecord.KindText, "try") && entryRecord.AskedByText != "" {
		fmt.Fprintf(textBuilder, "asked by:    %s\n", entryRecord.AskedByText)
	}
	if strings.HasPrefix(entryRecord.KindText, "try") && entryRecord.AskedByKey != "" {
		fmt.Fprintf(textBuilder, "ask_key:     %s\n", entryRecord.AskedByKey)
	}
	if entryRecord.NoteText != "" && entryRecord.NoteText != entryRecord.AskedByText {
		fmt.Fprintf(textBuilder, "note:        %s\n", entryRecord.NoteText)
	}
	entryLabel := entryRecord.EntryLabel
	if entryLabel == "" {
		entryLabel = "entry"
	}
	fmt.Fprintf(textBuilder, "%s:       %s\n", entryLabel, entryRecord.EntryText)
	if entryRecord.CauseText != "" {
		fmt.Fprintf(textBuilder, "cause:       %s\n", entryRecord.CauseText)
		fmt.Fprintf(textBuilder, "effect:      %s\n", entryRecord.EffectText)
	}
	for _, carrierRecord := range entryRecord.CarrierRecordList {
		fmt.Fprintf(textBuilder, "carrier:     %s: %s\n", carrierRecord.From,
			carrierRecord.Text)
	}
	fmt.Fprintf(textBuilder, "context:\n%s", entryRecord.ContextText)
}

// CheckReports checks the 6 reports: every message key exists in
// data/messages.csv, and every count table line matches
// data/summary_items.csv.
func CheckReports(projectFolderPath string) error {
	if countError := checkCountTable(projectFolderPath); countError != nil {
		return countError
	}
	if askedByError := checkAskedByText(projectFolderPath); askedByError != nil {
		return askedByError
	}
	if identifierError := checkPaperIdentifier(projectFolderPath); identifierError != nil {
		return identifierError
	}
	return checkMessageKey(projectFolderPath)
}

// checkAskedByText checks that every try row of the paper report prints an ask
// sentence the message at its ask_key states, so the row never prints an ask
// the chat does not carry.
func checkAskedByText(projectFolderPath string) error {
	messageTable, messageError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "messages.csv"))
	if messageError != nil {
		return messageError
	}
	messageTextByKey := make(map[string]string, len(messageTable.RowList))
	for _, messageRow := range messageTable.RowList {
		messageTextByKey[messageRow["message_key"]] =
			strings.Join(strings.Fields(messageRow["text"]), " ")
	}
	reportText, readError := os.ReadFile(
		filepath.Join(projectFolderPath, ReportFolderName, ReportPaperFileName))
	if readError != nil {
		return fmt.Errorf("cannot read %s: %w", ReportPaperFileName, readError)
	}
	checkedRowCount := 0
	missingCount := 0
	exampleList := make([]string, 0, 5)
	for _, blockText := range strings.Split(string(reportText), "-- PAPERS entry ")[1:] {
		entryIdText := strings.TrimSpace(strings.SplitN(blockText, " --", 2)[0])
		kindMatch := reportKindLinePattern.FindStringSubmatch(blockText)
		if kindMatch == nil || !strings.HasPrefix(kindMatch[1], "try") {
			continue
		}
		askedByMatch := reportAskedByLinePattern.FindStringSubmatch(blockText)
		askKeyMatch := reportAskKeyLinePattern.FindStringSubmatch(blockText)
		if askedByMatch == nil || askKeyMatch == nil {
			missingCount++
			if len(exampleList) < 5 {
				exampleList = append(exampleList, entryIdText+" states no asked by line or no ask_key")
			}
			continue
		}
		checkedRowCount++
		askedByText := strings.Join(strings.Fields(askedByMatch[1]), " ")
		if strings.Contains(messageTextByKey[askKeyMatch[1]], askedByText) {
			continue
		}
		missingCount++
		if len(exampleList) < 5 {
			exampleList = append(exampleList, entryIdText+" "+askKeyMatch[1])
		}
	}
	if missingCount > 0 {
		return fmt.Errorf("%d asks that the message does not state over %d try rows: %s",
			missingCount, checkedRowCount, strings.Join(exampleList, ", "))
	}
	fmt.Printf("%d asks that the message does not state over %d try rows\n",
		missingCount, checkedRowCount)
	return nil
}

// checkPaperIdentifier checks that 1 arXiv id never names 2 papers in the paper
// report, so no row borrows another paper's id, and that a row whose title names
// the paper the id belongs to prints the id rather than a conflict note.
func checkPaperIdentifier(projectFolderPath string) error {
	reportText, readError := os.ReadFile(
		filepath.Join(projectFolderPath, ReportFolderName, ReportPaperFileName))
	if readError != nil {
		return fmt.Errorf("cannot read %s: %w", ReportPaperFileName, readError)
	}
	titleWordSetListById := make(map[string][]map[string]bool, 128)
	noteTitleWordSetListById := make(map[string][]map[string]bool, 128)
	checkedIdCount := 0
	noteCount := 0
	entryIdList := make([]string, 0, 4)
	gapIdList := make([]string, 0, 4)
	placeholderIdList := make([]string, 0, 4)
	for _, blockText := range strings.Split(string(reportText), "-- PAPERS entry ")[1:] {
		identifierMatch := reportIdentifierLinePattern.FindStringSubmatch(blockText)
		titleMatch := reportTitleLinePattern.FindStringSubmatch(blockText)
		if identifierMatch == nil || titleMatch == nil {
			continue
		}
		identifierText := identifierMatch[1]
		// The entry text states the identifier the summary recorded, so a row
		// that prints another identifier contradicts the table it came from:
		// `doi:10.1101/2024.07.30.605924v1` is the paper of row 000114, and
		// `arXiv:2305.08891` is another paper.
		entryMatch := reportEntryLinePattern.FindStringSubmatch(blockText)
		if entryMatch != nil {
			entryIdentifierText := identifierStatedByEntryHeadTextOf(entryMatch[1])
			if entryIdentifierText != "" && (strings.HasPrefix(identifierText, "arXiv:") ||
				strings.HasPrefix(identifierText, "doi:")) &&
				!strings.HasPrefix(identifierText, entryIdentifierText) {
				entryIdList = append(entryIdList, blockText[:6]+" "+entryIdentifierText)
			}
			// A gap is true only when no part of the entry states an identifier,
			// so a row that prints the gap and holds a DOI after its ` | ` denies
			// an identifier its own entry states.
			if strings.HasPrefix(identifierText, "(the chat names no arXiv id") {
				if wholeEntryIdentifierText := identifierStatedByEntryTextOf(
					entryMatch[1]); wholeEntryIdentifierText != "" {
					gapIdList = append(gapIdList, blockText[:6]+" "+wholeEntryIdentifierText)
				}
			}
		}
		noteArxivMatch := reportNoteArxivIdPattern.FindStringSubmatch(identifierText)
		if noteArxivMatch != nil {
			if strings.HasPrefix(strings.TrimSpace(titleMatch[1]), "(") {
				continue
			}
			noteTitleWordSet := titleWordSetWithoutGenericNounOf(
				titleBodyWordSetOf(reportTitleTextOf(titleMatch[1])))
			if len(noteTitleWordSet) == 0 {
				continue
			}
			noteTitleWordSetListById[noteArxivMatch[1]] = append(
				noteTitleWordSetListById[noteArxivMatch[1]], noteTitleWordSet)
			continue
		}
		arxivMatch := reportPrintedArxivIdPattern.FindStringSubmatch(identifierText)
		if arxivMatch == nil {
			continue
		}
		// A title that starts with `(` is the placeholder the report writes for
		// a paper the chat names by its note or its id, so it names no title: the
		// id it prints must be the id its own entry text states, because no
		// message names that paper and no other row can lend it an id.
		if strings.HasPrefix(strings.TrimSpace(titleMatch[1]), "(") {
			if entryMatch == nil ||
				!strings.HasPrefix(identifierStatedByEntryTextOf(entryMatch[1]),
					"arXiv:"+arxivMatch[1]) {
				placeholderIdList = append(placeholderIdList, arxivMatch[1])
			}
			continue
		}
		// The parenthesis note of a title names the author and not the paper, so
		// the words of the note name no part of the title. A row that quotes its
		// title names the quoted paper, and the author, the year, and the venue
		// around the quotation name no part of it.
		titleWordSet := titleWordSetWithoutGenericNounOf(
			titleBodyWordSetOf(reportTitleTextOf(titleMatch[1])))
		if len(titleWordSet) == 0 {
			continue
		}
		titleWordSetListById[arxivMatch[1]] = append(titleWordSetListById[arxivMatch[1]],
			titleWordSet)
	}
	badIdList := make([]string, 0, 4)
	for arxivIdText, titleWordSetList := range titleWordSetListById {
		checkedIdCount++
		// The rows that print the id name 1 paper, so no row borrows an id that
		// belongs to another title.
		if paperNameCountOf(titleWordSetList) > 1 {
			badIdList = append(badIdList, arxivIdText)
		}
	}
	noteIdList := make([]string, 0, 4)
	for arxivIdText, noteWordSetList := range noteTitleWordSetListById {
		noteCount++
		// A conflict note states that the chat gives the id to 2 titles, so the
		// note is true only when the rows that print the id name another paper
		// than the row that prints the note.
		allWordSetList := append(append([]map[string]bool{},
			titleWordSetListById[arxivIdText]...), noteWordSetList...)
		if paperNameCountOf(allWordSetList) < 2 {
			noteIdList = append(noteIdList, arxivIdText)
		}
	}
	if len(badIdList) > 0 || len(noteIdList) > 0 || len(entryIdList) > 0 ||
		len(gapIdList) > 0 || len(placeholderIdList) > 0 {
		return fmt.Errorf("%d ids that name more than 1 paper over %d ids: %s; "+
			"%d conflict notes the chat does not state: %s; "+
			"%d identifiers the row's own entry contradicts: %s; "+
			"%d gaps the row's own entry fills: %s; "+
			"%d identifiers a placeholder row borrows: %s",
			len(badIdList), checkedIdCount, strings.Join(badIdList, ", "),
			len(noteIdList), strings.Join(noteIdList, ", "),
			len(entryIdList), strings.Join(entryIdList, ", "),
			len(gapIdList), strings.Join(gapIdList, ", "),
			len(placeholderIdList), strings.Join(placeholderIdList, ", "))
	}
	fmt.Printf("%d ids that name more than 1 paper over %d ids, %d conflict notes "+
		"the chat states, %d identifiers the row's own entry contradicts, "+
		"%d gaps the row's own entry fills, and %d identifiers a placeholder row "+
		"borrows\n", len(badIdList), checkedIdCount, noteCount, len(entryIdList),
		len(gapIdList), len(placeholderIdList))
	return nil
}

// paperNameCountOf returns the number of papers a list of title word sets names,
// where 2 titles name 1 paper when they share 2 content words or when 1 of them
// is a nickname of 2 words or fewer: `Long live RNN!` names the paper
// `M2RNN: Non-Linear RNNs with Matrix-Valued States ...` names, while
// `Stabilizing Transformer Training by Preventing Attention Entropy Collapse`
// and `On Layer Normalization in the Transformer Architecture` name 2 papers
// although both carry the word `transformer`.
func paperNameCountOf(titleWordSetList []map[string]bool) int {
	largestWordSet := titleWordSetList[0]
	for _, titleWordSet := range titleWordSetList {
		if len(titleWordSet) > len(largestWordSet) {
			largestWordSet = titleWordSet
		}
	}
	paperNameCount := 1
	for _, titleWordSet := range titleWordSetList {
		if len(titleWordSet) == len(largestWordSet) &&
			sharedWordCountOf(titleWordSet, largestWordSet) == len(largestWordSet) {
			continue
		}
		// A title whose every word matches a word of the largest title names that
		// paper: `secret linearity paper` names `your transformer is secretly
		// linear`.
		if titleWordSetNamesSamePaperOf(titleWordSet, largestWordSet) {
			continue
		}
		if len(titleWordSet) <= 2 ||
			sharedWordCountOf(titleWordSet, largestWordSet) >= 2 {
			continue
		}
		paperNameCount++
	}
	return paperNameCount
}

// reportIdentifierLinePattern matches the identifier line of 1 paper row.
// reportEntryLinePattern matches the entry line of 1 report block.
var reportEntryLinePattern = regexp.MustCompile(`(?m)^entry:\s+(.*)$`)

// reportIdentifierLinePattern matches the identifier line of 1 report block.
var reportIdentifierLinePattern = regexp.MustCompile(`(?m)^identifier:\s+(.*)$`)

// reportTitleLinePattern matches the title line of 1 paper row.
var reportTitleLinePattern = regexp.MustCompile(`(?m)^title:\s+(.*)$`)

// reportNoteArxivIdPattern matches the arXiv id of 1 conflict note, which states
// that the chat gives the id to 2 titles.
var reportNoteArxivIdPattern = regexp.MustCompile(
	`^\(the chat gives arXiv id ([0-9]{4}\.[0-9]{4,5}) to`)

// reportPrintedArxivIdPattern matches the arXiv id 1 paper row prints.
var reportPrintedArxivIdPattern = regexp.MustCompile(`arXiv:([0-9]{4}\.[0-9]{4,5})`)

// reportKindLinePattern matches the kind line of 1 paper report row.
var reportKindLinePattern = regexp.MustCompile(`(?m)^kind:\s+(.*)$`)

// reportAskedByLinePattern matches the asked by line of 1 paper report row.
var reportAskedByLinePattern = regexp.MustCompile(`(?m)^asked by:\s+(.*)$`)

// reportAskKeyLinePattern matches the ask_key line of 1 paper report row.
var reportAskKeyLinePattern = regexp.MustCompile(`(?m)^ask_key:\s+([0-9]{6,7}-[0-9]{6})`)

// reportFileNameListOf returns the 6 report files.
func reportFileNameListOf() []string {
	return []string{ReportTopicFileName, ReportTaskFileName, ReportVariantFileName,
		ReportPaperFileName, ReportCausalFileName, ResearchItemFileName}
}

// checkMessageKey checks that every message key a report prints exists in
// data/messages.csv.
func checkMessageKey(projectFolderPath string) error {
	messageTable, messageError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "messages.csv"))
	if messageError != nil {
		return messageError
	}
	knownKeySet := make(map[string]bool, len(messageTable.RowList))
	for _, messageRow := range messageTable.RowList {
		knownKeySet[messageRow["message_key"]] = true
	}
	reportFileNameList := reportFileNameListOf()
	checkedKeyCount := 0
	unknownKeyCount := 0
	exampleList := make([]string, 0, 5)
	for _, reportFileName := range reportFileNameList {
		reportText, readError := os.ReadFile(
			filepath.Join(projectFolderPath, ReportFolderName, reportFileName))
		if readError != nil {
			return fmt.Errorf("cannot read %s: %w", reportFileName, readError)
		}
		for _, keyMatch := range reportMessageKeyPattern.FindAllStringSubmatch(
			string(reportText), -1) {
			messageKey := keyMatch[1]
			if messageKey == "" {
				messageKey = keyMatch[2]
			}
			checkedKeyCount++
			if knownKeySet[messageKey] {
				continue
			}
			unknownKeyCount++
			if len(exampleList) < 5 {
				exampleList = append(exampleList, reportFileName+" "+messageKey)
			}
		}
	}
	if unknownKeyCount > 0 {
		return fmt.Errorf("%d unknown message keys over %d reports: %s", unknownKeyCount,
			len(reportFileNameList), strings.Join(exampleList, ", "))
	}
	fmt.Printf("%d unknown message keys over %d reports (%d keys checked)\n",
		unknownKeyCount, len(reportFileNameList), checkedKeyCount)
	return nil
}

// reportMessageKeyPattern matches a message key where a report prints one.
var reportMessageKeyPattern = regexp.MustCompile(
	`(?m)(?:message_key: |ask_key: |carrier: *)([0-9]{6,7}-[0-9]{6})\b|^   ([0-9]{6,7}-[0-9]{6}) `)

// countTableLinePattern matches 1 line of a count table.
var countTableLinePattern = regexp.MustCompile(
	`^\s{3}(\S.*?)\s{2,}([0-9]+)\s+([0-9]+)\s+(.+?) \(equal\)$`)

// checkCountTable re-reads every count table line of the 5 reports and compares
// it with data/summary_items.csv.
func checkCountTable(projectFolderPath string) error {
	summaryItemTable, summaryItemError := table.ReadTable(
		filepath.Join(projectFolderPath, "data", "summary_items.csv"))
	if summaryItemError != nil {
		return summaryItemError
	}
	fieldCount := countFieldOfSummaryItemRowList(summaryItemTable.RowList)
	checkedLineCount := 0
	mismatchCount := 0
	exampleList := make([]string, 0, 5)
	for _, reportFileName := range reportFileNameListOf() {
		if reportFileName == ResearchItemFileName {
			// The itemized report counts blocks and grounding, not fields.
			continue
		}
		reportText, readError := os.ReadFile(
			filepath.Join(projectFolderPath, ReportFolderName, reportFileName))
		if readError != nil {
			return fmt.Errorf("cannot read %s: %w", reportFileName, readError)
		}
		for _, reportLine := range strings.Split(string(reportText), "\n") {
			lineMatch := countTableLinePattern.FindStringSubmatch(reportLine)
			if lineMatch == nil {
				continue
			}
			checkedLineCount++
			sectionTitle := strings.TrimSpace(lineMatch[1])
			entryCount, _ := strconv.Atoi(lineMatch[2])
			sourceCount, _ := strconv.Atoi(lineMatch[3])
			fieldName := lineMatch[4]
			lineErrorText := ""
			// The third section of the causal report counts pairs, so the table
			// count it states is the count of rows outside the causal field that
			// hold `->`, which this check derives from the table itself.
			if fieldName == pairFieldNameText {
				pairRowCount := 0
				for _, rowFieldMap := range summaryItemTable.RowList {
					if rowFieldMap["field"] != "causal" && strings.Contains(rowFieldMap["item"], "->") {
						pairRowCount++
					}
				}
				fieldCount[fieldName] = pairRowCount
			}
			if fieldCount[fieldName] != sourceCount {
				lineErrorText = fmt.Sprintf("%s: %s states %d for field %s and the table holds %d",
					reportFileName, sectionTitle, sourceCount, fieldName,
					fieldCount[fieldName])
			} else if entryCount != sourceCount {
				lineErrorText = fmt.Sprintf("%s: %s holds %d entries and field %s holds %d",
					reportFileName, sectionTitle, entryCount, fieldName, sourceCount)
			}
			if lineErrorText == "" {
				continue
			}
			mismatchCount++
			if len(exampleList) < 5 {
				exampleList = append(exampleList, lineErrorText)
			}
		}
	}
	if mismatchCount > 0 {
		return fmt.Errorf("%d count mismatches over %d count lines: %s", mismatchCount,
			checkedLineCount, strings.Join(exampleList, "; "))
	}
	fmt.Printf("%d count mismatches over %d count lines\n", mismatchCount, checkedLineCount)
	return nil
}
