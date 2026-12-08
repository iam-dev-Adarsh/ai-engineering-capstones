# Bounded database agent

A local Qwen agent answers questions about the Chinook music-store database
through explicit SQLite tools. The loop is written in Python without an agent
framework and enforces a ten-step ceiling, a generated-token budget, a read-only
SQL interface, and `final_answer` as the only completion path.

## Dataset and gold answers

The database is the `Chinook_Sqlite.sqlite` asset from
[lerocha/chinook-database v1.4.5](https://github.com/lerocha/chinook-database/releases/tag/v1.4.5).
Its SHA-256 is
`bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a`.
The 20 questions and their independently executed SQL answer queries are in
`questions.json`. `prepare_questions.py` runs each gold query directly against
SQLite, verifies that it returns exactly one scalar, and records the answer.
The source database is downloaded locally and excluded from Git; the script
checks the pinned checksum before accepting it.

## Tools and guardrails

- `list_tables` lists only user-facing Chinook tables.
- `describe_table` returns column types, primary keys, and foreign-key links.
- `run_sql` opens the database with SQLite's read-only URI mode. A SQLite
  authorizer and `query_only` also reject writes, schema changes, and access to
  the private idempotency ledger. It executes one statement, interrupts
  overlong SQLite virtual-machine work, and caps returned rows and text size.
  SQL errors are returned as tool results so the model can repair its query.
- `create_playlist` writes only after an explicit request. It stores the key,
  request hash, and playlist ID in one transaction. Reusing the key with the
  same request returns the existing row; reusing it for different input returns
  a conflict.
- `final_answer` is the only success path. Plain assistant prose is not treated
  as a completed run.

The loop permits at most 10 model turns, uses an 8,192-token context, and limits
generated output to 1,024 tokens total (at most 192 per turn). The output-token
budget is enforced with Ollama's `num_predict` and checked against returned
usage. Prompt and completion tokens are both recorded as total measured tokens.
Temperature is zero.

Every agent step is written immediately as one JSONL record containing the
messages, tool call, result, prompt/completion tokens, and elapsed time. Full
traces stay local under `traces/`; each run also has a compact result line in
`artifacts/runs_before.jsonl` or `artifacts/runs_after.jsonl`.

## Run it

Use Python 3.12 and PowerShell. From the repository root:

```powershell
Set-Location .\07-bounded-db-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\prepare_data.py
.\.venv\Scripts\python.exe .\prepare_questions.py
.\.venv\Scripts\python.exe -m pytest -q
```

The agent itself uses only the Python standard library. `requirements.txt`
contains `pytest` for the focused tests.

Install Ollama separately if needed, start its local service, and pull the
evaluation model:

```powershell
ollama pull qwen2.5:7b
```

If `ollama` is not on `PATH` in PowerShell, use its default Windows install
location:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:7b
```

The benchmark runs the same 20 questions five times each before and after the
measured fix:

```powershell
.\.venv\Scripts\python.exe .\run_benchmark.py --phase before
# Inspect the failed runs in .\traces\before\
.\.venv\Scripts\python.exe .\run_benchmark.py --phase after
```

An interrupted phase can be resumed with the same model digest and prompt hash;
the runner rejects mismatched settings rather than combining incompatible runs.
After both phases, `artifacts/results.md` and `artifacts/results.json` contain
the aggregate and per-question scorecards.

Run the forced-timeout idempotency demonstration independently:

```powershell
.\.venv\Scripts\python.exe .\run_retry_demo.py
```

It copies the downloaded database to a separate local demo file, commits one
playlist, simulates losing the first acknowledgment, retries with the same key,
and verifies exactly one matching playlist row. The original dataset remains
unchanged. Its two-step trace is saved at `artifacts/retry_test.jsonl`.

## Results

Both phases used the same `qwen2.5:7b` digest and all 20 questions were run five
times. The fixed prompt raised exact-answer success by 30 percentage points and
lowered average steps and tokens; no run exceeded the ten-step ceiling.

| Phase | Correct runs | Per-run success | pass^3 | Avg. steps | Avg. total tokens |
|---|---:|---:|---:|---:|---:|
| Before fix | 35/100 | 35.0% | 32.6% | 7.88 | 7,664.6 |
| After fix | 65/100 | 65.0% | 62.6% | 6.33 | 5,946.5 |

The largest baseline failure category was plain text instead of a
`final_answer` call (55 runs). The generated
[`artifacts/results.md`](./artifacts/results.md) contains the full per-question
scorecard, failure breakdown, and reproducibility details;
[`artifacts/results.json`](./artifacts/results.json) contains the same data in
machine-readable form.

pass^3 is defined as the mean across questions of each question's observed
success fraction across five runs, cubed. It estimates the probability of three
independently sampled attempts all succeeding on a question.

## Engineering challenges and fixes

- **A repeated request can commit but lose its acknowledgment:** The write tool
  records the idempotency key and playlist row in one SQLite transaction. The
  forced-timeout retry test proves the second call returns the original playlist
  instead of inserting another.
- **SQL errors need to support recovery without allowing writes:** The read tool
  returns SQLite's diagnostic text to the model while opening the database
  read-only and enforcing a read-only authorizer. The write tool is a separate,
  explicit function.
- **A response that looks finished may not be a valid agent completion:** The
  baseline trace showed the model returning plain prose after a correct SQL
  result, then repeating SQL until it exhausted the turn limit. The loop accepts
  only `final_answer`; the after-phase prompt adds a concrete final-answer
  example and a clearer recovery reminder. The scorecard records whether this
  fix improved success.
- **SQLite context managers do not close connections:** A test exposed handles
  staying open across read operations. Production read paths now use
  `contextlib.closing`, and the test fixture closes its connection explicitly.
- **SQL errors must be recoverable without making the database writable:** The
  read tool returns SQLite diagnostics to the agent, but combines read-only URI
  mode, `query_only`, and an authorizer to reject writes and hidden-ledger
  access. Playlist creation remains a separate explicit tool.
- **A write can commit while its acknowledgment times out:** The idempotency
  key and playlist row are stored transactionally. The forced-timeout demo
  retries the same request and checks that only one matching playlist exists.
- **Repeated benchmarks can be interrupted or accidentally mixed:** Every run
  is flushed to JSONL, and resume checks the model digest and prompt hash.
  Fixed SQL gold answers are checked before scoring; no model grades itself.

## Attribution and AI assistance

The Chinook database is distributed by its upstream repository under the MIT
License; see the release and repository license before redistribution. Ollama
and Qwen2.5 have their own licensing terms. The evaluation runs locally and
requires no API key.

AI tools assisted with implementation, debugging, test and report preparation,
and local evaluation. The project scope and acceptance criteria were
user-defined.
