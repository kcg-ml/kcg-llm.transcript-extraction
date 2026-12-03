# pi.261122.llm-idea-extraction

Turn the Telegram chat export between `Synth` and `Vlad [russia][ml]` into a
searchable index, then into reports a reader acts on.

## What the repository delivers

| deliverable | holds |
| --- | --- |
| `data/index.csv` | every extracted entry of every answered window, 1 row per entry |
| `ml-list.txt` | every paper, talk, repository, method, model, and concept the chat names, with a count and its message keys |
| `reports/research-topics.txt` | the topics and the open directions, each with its message key and the messages of its window |
| `reports/research-tasks.txt` | the planned experiments and the proposed tasks, with the same context |
| `reports/llm-variants.txt` | every row of 14 fields, marked with whether it names a change to an existing artifact, and the phrase it matched |
| `reports/papers-to-try.txt` | every paper the chat names, marked with whether the chat asks a reader to read, try, or reproduce it, with the asking sentence and its message key |
| `reports/causal-reasons.txt` | the `<cause> -> <effect>` pairs and the reasons a speaker gives |
| `reports/research-items.txt` | 1 self-contained block per research item: what it is, its reason, its causal pair, what should be tested, the verbatim message that carries it, and the 2 messages around it |

The 5 reports are written by `transcriptextraction directions` and the itemized
one by `transcriptextraction research-items`, from tables that already exist.
Both stages make no model call.

Every block states how the stage found the carrier message: `id` for the
message id the entry appends, `exact` for a message the entry quotes, `words N`
for the message that shares N content words with the entry, `weak 1` for 1
word, and `window` for the first message of the window when no message shares a
word. A window of more than 20 messages prints the 5 messages before the
carrier and the 5 after it; a window of 10 messages prints all of them.

The stage splits an entry at ` | `, `; `, and `, ` and resolves each part, so a
list of 6 topics prints the 6 messages that carry them. A part no message
matches adds no carrier; only an entry whose parts all fail falls back to
`window`.

Each count table states the count the file holds beside the count
`data/summary_items.csv` holds for the same field, and the 2 numbers are equal
because every section holds every row of the field its line names. The stage
returns an error and writes no file when a line holds a part of a field: a
variant stays in the section of its own field and is marked there.
`transcriptextraction check-reports` recomputes every count line and prints
`0 count mismatches over N count lines`, then prints
`0 unknown message keys over 6 reports (N keys checked)`.

A paper row states `try (matched: <phrase>)` only when a chat message states
the sentence that asks for the paper, so every `try` row carries `asked by` and
`ask_key`. The identifier comes from the entry text, the paper table, or the 1
carrier message that holds an arXiv id with 3 content words of the title; the
stage never borrows an id from another window, so a paper the chat names without
an id states the gap.

The itemized report grounds each block: it counts the content words of 4
letters or more that the item shares with its carrier message, prints `yes` for
2 or more, `weak` for 1, and `none` for 0, so a reader judges the quote and
never trusts a label.

## The 2 exports

| folder | holds | messages |
| --- | --- | --- |
| `extract.telegram-log.vlad/` | text only, `photo` is a placeholder | 10411 |
| `extract.telegram-log.vlad-images/` | text plus `photos/*.jpg` | 2199 |

Read the text from the text export and the photos from the image export, and
join the 2 on the message id.

## The chain

Every stage is a Go package in a project folder named
`<tier>-transcriptextraction-<project>`. A group of declarations is a
sub-folder and its own package. There is no Python in this repository.

| group | reads | writes |
| --- | --- | --- |
| `t1-...-export/read` | `extract.telegram-log.vlad/result.json` | `data/messages.csv` and 6 side tables |
| `t1-...-split/*` | `data/messages.csv` | `data/parts_*.csv` |
| `t1-...-reference/collect` | `data/messages.csv` | `data/references.csv` |
| `t1-...-translate/table` | `data/messages.csv` | `data/translations.csv`, prompts |
| `t1-...-window/window` | `data/messages.csv` | `data/windows.csv` |
| `t1-...-window/prompt` | `data/windows.csv` | `prompts/` |
| `t2-...-relevance/*` | windows, translations | `data/relevance*.csv` |
| `t2-...-photo/*` | `extract.telegram-log.vlad-images/result.json` | `data/photos.csv`, prompts |
| `t2-...-idea/*` | `data/messages.csv` | `prompts/idea-extraction-*.txt` |
| `t2-...-aggregate/parse` | answers | `data/summaries.csv`, `data/summary_items.csv` |
| `t2-...-aggregate/rollup` | answers | the merge prompts of the whole-chat tree |
| `t2-...-aggregate/index` | answers | `data/index*.csv` |
| `t2-...-aggregate/photoindex` | photo answers | the photo rows of `data/index.csv` |
| `t2-...-aggregate/mllist` | idea rows, papers, concepts | `ml-list.txt` |
| `t2-...-aggregate/directions` | summary rows, windows, messages | the 5 files under `reports/` |
| `t3-...-job/run` | prompts | `model-answer/job/<job>/done/<id>.txt` |
| `t4-...-chain/chainrun` | — | runs the rule stages in order |
| `t0-...-table/*` | — | reads and writes a CSV table, and the shared text rules |

`cmd/command` is the only entry point. Its subcommands include `extract`,
`split`, `references`, `translate`, `windows`, `relevance-windows`,
`relevance-solo`, `relevance-consensus`, `photos`, `photo-index`,
`idea-windows`, `idea-index`, `idea-paper`, `idea-concept`, `aggregate`,
`ml-list`, `directions`, `research-items`, `check-reports`, `job`, and
`pipeline`. `cmd/csvcheck` checks the
column count of every CSV.

Run the rule stages with `./build.sh --rules`, then a model stage with
`transcriptextraction job`.

## Build and run

`./build.sh` compiles `cmd/transcriptextraction` and `cmd/csvcheck` into
`.build/`, runs `go vet ./...`, checks that every subcommand answers `--help`
with exit 0, and checks that every CSV in `data/` has the column count its
header states. `./build.sh --clean` removes `data/`, `model-answer/`,
`prompts/`, and `logs/` first. `./build.sh --rules` also runs the rule stages.

A model stage runs through `transcriptextraction job`, which is durable: it
writes one answer file per unit, resumes where it stopped, and stops when the
pending count does not fall.

```
.build/transcriptextraction job --job summary-window-of-whole-chat --jobs 8 --poll 30
.build/transcriptextraction job --job summary-window-of-whole-chat --status
```

## The 14 fields of 1 summary

`TOPICS`, `PAPERS`, `TALKS`, `CODE`, `METHODS`, `MODELS`, `EXPERIMENTS`,
`RESULTS`, `REASONS`, `CAUSAL`, `CLAIMS`, `OPEN`, `SUGGESTIONS`, `QUOTES`.
A photo answer adds `SHOWS`, `TEXT`, `TOPIC`, `RELEVANCE`, `NUMBERS`, `TERMS`.

`data/summary_items.csv` holds 1 row per entry of 1 field of 1 answered window,
with the columns `window_id`, `window_kind`, `month`, `field`, `item_index`,
`item`, `item_head`. It carries no message key, so a reader finds the message
through the window.

## The message id

`message_key` is `<telegram message id:06d>-<yymmdd>`, for example
`760238-260219`. A part of a message adds `-P<index>`. A photo row uses the
same key as its message.

## Folders

- `data/` holds the CSV tables and is the source of truth for every later stage.
- `prompts/` holds one prompt file per window and per photo.
- `model-answer/` holds one answer file per unit, plus `model-answer/job/<job>/`
  for the durable runner, which keeps its state in `state.jsonl`.
- `reports/` holds the 5 reports a reader opens.
- `logs/` holds `<job>.progress.log` for each durable job.
- `internal/` holds the tier projects and their groups, and `cmd/` the 2 commands.

## Go only

This repository holds Go and no Python. A new stage adds a group, a subcommand,
and a row in the chain table above.

## Naming

Every identifier names the thing it holds and the place it sits: `UpperCamelCase`
for an exported name, `lowerCamelCase` for an unexported one. The name is a path
from the general to the specific, and the shape is the last word, so a list of
window records is `windowRecordList`.

A function that returns a value derived from its arguments and reads no file is
named `<noun>Of`: `MessageKeyOf(messageId, dateText)`. A function that reads or
writes a file states that in its name: `readReportInputTables`,
`writeReportFile`.

Never write `var`, `tmp`, `buf`, `res`, `val`, `data`, `info`, `obj`, `item`,
`record`, `line`, `object`, `result`, `piece`, `value`, or `rows` as a name.
A name that needs a comment to explain it is wrong, so rename it.
