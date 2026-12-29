# Finnish Document Intelligence

Find cited answers in Finnish PDFs, compare dated editions, and confirm the wording on highlighted original pages. The new entry points require no API key. The 2023 instructions below the local preview in README are historical.

![Desktop view](docs/preview.png)

## First run from GitHub

Use Python 3.10 in an isolated environment. Run these commands from the repository directory in PowerShell.

```powershell
python -m pip install -r requirements-studio.txt
python prepare_example.py
$env:NEWGEN_DATA = (Resolve-Path .example-data).Path
python studio.py serve
```

Open [the local app](http://127.0.0.1:8807/) and stop it with Ctrl+C. For macOS or Linux, use `export NEWGEN_DATA="$PWD/.example-data"` in place of the PowerShell assignment. In the same environment, `python studio.py run` returns JSON. The setup script is a one-time step.

The script creates two entirely fictional Finnish training documents. The preview uses these editions. All example rules and values are invented. The historical audit below uses separate source documents. Use Choose documents to select your own PDFs. Missing or corrupt files are never silently replaced.

### Workstation setup

The development workspace keeps the larger study files outside Git. To use them, unset NEWGEN_DATA or set it to the full input directory. Some integration tests require those files and report skips on a standalone checkout.

Use the `base` environment on this workstation. From this folder, run the following in PowerShell.

```powershell
& "$HOME\anaconda3\python.exe" -B studio.py serve
```

Open [the application](http://127.0.0.1:8807/). The server binds to loopback only. Stop with Ctrl+C. Use the same interpreter for batch operation and tests.

```powershell
python studio.py run
python studio.py run --request request.json --out result.json
python -m unittest -v test_engine
```

The first batch command uses the reference workflow. The second reads a UTF-8 JSON object and creates a new file. The default data location is two levels above this repository under `datasets/07`. Set NEWGEN_DATA to override. Keep sensitive source files, outputs and large weights outside Git.

## Ask a question

```powershell
python RAG_full_script.py data --question "Miten tilapäisen kotihoidon kesto muuttui?"
python GUI_mvp.py
python evaluate.py
```

The first command keeps the original single-folder workflow. Without --question it prompts until q. The second opens the new local reader. The third tests both methods against the validation set.

Use `{"question":"Miten tilapäisen kotihoidon kesto muuttui?","semantic":false}` as a request. Supply `path` for one PDF or a folder, or set both `old` and `new`. For exactly two PDFs, `{"op":"compare"}` lists likely revisions, relocations and unmatched passages. Enter paths explicitly to ensure the correct order. A page request takes op page, document id, page, quote and optional sha256 from the response. The reader rejects changed source hashes.

The lexical ranker uses prefix overlap, section context and query coverage. Local latent semantic analysis can rerank results. Unrelated questions can trigger abstention. The viewer highlights changed words using set membership and can flag differences in negative expressions. Confirm meaning by reading the page. A changed page number may reflect formatting alone. Small PDFs are cached in memory until eviction or server exit. Stop the server to clear private material.

The example uses Central Finland wellbeing services county criteria effective 1 January 2023 and 1 July 2025, 33 and 27 pages. The publications cover different services. Their shared home-care and support-services sections are the basis for the four historical checks. Local source URLs and verification notes accompany the PDFs.

## Evidence and limits

11 tests passed with the full reference inputs. Lexical and optional local LSA each returned all eight manually located passages first, with exact sections, pages, quote fragments and working highlights. All four known changes were paired and four unrelated questions triggered abstention across both documents. Warm lexical checks took 40–56 ms for those questions.

**Remaining work.** Review the remaining candidate changes by hand. The small known set is a regression check. Omission does not establish repeal. Scans require OCR. No current entitlement or fee conclusions. Folder searches list unreadable files in the warnings. Select two readable PDFs explicitly to compare them.

Browser measurements and screenshots for this workstation are in the programme evidence folder under 07. The screenshot is a local example. See [the plan](PLAN.md) for source lineage and intended validation. Preserve attribution to Juhani Merilehto. The original authors and institutions assume no liability for results. Original notices and dataset restrictions continue to apply.
