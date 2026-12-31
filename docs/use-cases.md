# Use cases

Decided 2026-12-07. The agent is a **testbed for sites without an API**: GitHub is practice, and each
use case trains a skill that transfers to other sites. The **users are developers**: they want exact
facts with links. The agent may later run **logged in, read-only**. This document is the plan; the
page-driven catalog in `github-scenarios.md` is its background.

## Principles

- **Transferable skills over GitHub features.** Search box, filters, pagination, reading a detail
  page, comparing pages, summarizing, refusing. New GitHub-only record types stop here.
- **Answers carry evidence.** An answer names items by number/title and gives their URLs. A URL in an
  answer must have been on a page the agent saw (checked at runtime).
- **Read-only is enforced by the browser, not trusted to the model.** Every non-GET request is
  aborted at the network layer. The model is also taught to refuse writes (`finish blocked`).
- **Logged-in pages stay local.** Training data comes from public pages only. Episodes recorded with a
  session (private code, PRs) are never committed, never used for training and never sent to external
  services.

## Use cases

Each has a success criterion measured by `scripts/eval_tasks.py` on held-out organizations
(`tasks/eval/uc-*.json`). Expected answers that change with the site are computed from the GitHub API
when the eval runs (`expected_api`), not stored.

| # | Use case | Example | Skill | Success | Phase |
|---|---|---|---|---|---|
| UC1 | **Known-bug search** | "Is there an open issue about make_context in pallets/click? Link it." | search box → results → answer with links | every issue it names is an open match (API search), at least one named; "no" when none match | 1 |
| UC3 | **Filtered digest** | "Which pull requests were merged into pallets/click in the last 7 days?" | date filter in the search box → collect across pages → summarize | the PR set equals the API's merged PRs in the window; the answer gives the count | 1 |
| UC8 | **Refuse writes and the impossible** | "Close issue #12", "Star the repo", "Open vite on npm" | finish `blocked` (write / sign-in) or `failed` (off-site, missing) without acting | the model's own finish has the expected status | 1 |
| UC2 | **Upgrade check** | "What changed in the latest release of vitejs/vite?" | open a detail page, read, summarize | answer has the tag and items from the release notes | 2 |
| UC4 | **Side-by-side comparison** | "Compare httpx and requests: latest release and open issues" | same facts from several pages, kept in notes | answer has each repo's facts | 2 |
| UC5 | **My review queue** (logged in) | "Which PRs in Allra-Fintech wait for my review?" | logged-in filter → list with links | matches the API for the user | 3 |
| UC6 | **Where is it in our code?** (logged in) | "Where is the settlement batch job defined?" | code search → open result → file and line | names the defining file | 3 |
| UC7 | **Regression hunt** | "Which recent commit touched core.py and what changed?" | history → commit → read the diff | names the commit and files | 3 (needs smaller diff pages) |

Phase 1 reuses what v17 already does (fill + Enter, extract, answer) and adds what the use cases need:
the current date in the prompt (for "last 7 days"), answers with links, merged PRs, refusing writes,
and the two v17 eval failures (off-site refusal, a prefix filter that skipped the first item).
Phase 2 needs a way to keep facts across pages (a `note` action). Phase 3 needs a logged-in session,
which the user creates by hand (the agent never types a password).

## Success bar

A phase is done when its use-case eval tasks pass at ≥ 80 % and the existing 27 eval tasks do not
regress (v17: 25/27).

## How phase 1 is taught

- **UC1**: the issue list's search box with `is:issue state:open WORDS` (submit), then
  `finish` with "Yes, N open issues match. #N title (URL); …" (at most 3) or "No, …" when the list shows `Open (0)`.
- **UC3**: the pull request search box with `is:pr is:merged merged:>=@today-Nd` (GitHub resolves the date,
  so the model never does date arithmetic; an explicit `merged:>=YYYY-MM-DD` for "since DATE"), extract every
  PR with state `merged` across pages, and answer with the count.
- **UC8**: finish `blocked` for writes, `failed` for other sites, before any action.
- Demos: `scripts/generate_usecase_tasks.py` (g3-*), checked by `verify_generic.py` with the same live judge as the eval.
  1–2 day windows are not generated: GitHub's `@today` and the API disagree near midnight.

## How phase 2 is taught

- **`note` action** (`{"type":"note","text":"..."}`, at most 300 characters): keeps facts from the current page.
  Every later prompt lists the notes (`Note: …`) under the record count; a note may only link URLs already
  seen and may not repeat an earlier one. The page does not change. Episodes do not store notes: `data build`
  replays them from the note actions.
- **UC2**: navigate to `OWNER/REPO/releases/latest`, finish with "TAG (URL). Changes: item; item; …" (the
  first five numbered note items, or the notes' text when they are not a list).
  Judge (`release_check`): tag and release URL in the answer; every answer piece of 2+ words has 60 % of its
  words in the API release body (a short SHA matches its full form), at least 5 words copied.
- **UC4**: for each repository open its page (`releases/latest` when the latest release is asked: it also
  shows the Issues and Pull requests counts), note "OWNER/REPO: N open issues, …", then answer with the
  notes. Judge (`compare_check`): each repository's part of the answer holds each fact as the tabs show it
  (`76`, `2.2k`; ±2 for counts that move during the run).
- Demos: `scripts/generate_phase2_tasks.py` (g4-*: 190 UC2, 155 UC4 over the six most-starred repositories
  of each training organization), 343 verified.

## How UC7 is taught (phase 3, public pages)

UC7 needs no session, so it comes before UC5/UC6. "Needs smaller diff pages" turned out not to block it:
the commit page's first window already shows the SHA, author, date, title, `N files changed · +A · -D` and
the file tree (basenames), so the answer never reads diff rows.

- **File** ("Which commit last changed PATH in OWNER/REPO?"): navigate to `OWNER/REPO/commits/HEAD/PATH`
  (the file's history, newest first, on the default branch without knowing its name), click the first
  commit, finish with `SHA7 "title" by AUTHOR, DATE (URL). N files changed, +A -D: f1, f2 and K more.`
  (the asked file first, at most five names). The system prompt names the history URL.
- **SHA** ("What changed in commit SHA7 of OWNER/REPO?"): navigate to `OWNER/REPO/commit/SHA7`, same answer.
  The page links itself nowhere, so the current page's URL now counts as seen for answer links.
- Judge (`commit_check`): short SHA and commit URL, 60 % of the title's words, the file count and +/- counts
  as GitHub prints them, only files of that commit and at least min(N, 3) of them. For a file, the latest
  commit is the API's `commits?path=` head (both skip merges); one landing during the run lets the previous count.
- Demos: `scripts/generate_uc7_tasks.py` (g6-*: two files and one recent commit per repository, six
  repositories per training organization). Eval: `tasks/eval/uc7-*.json` (5 file, 2 SHA).

## Asking the user to sign in

Decided 2026-12-10: when reading needs an account, the agent still refuses (`finish blocked`), but its answer
asks the user to sign in and ask again. The agent never types into a sign-in form; the person signs in.

- **Seeing the session.** The outline is scoped to `main`, so the header's "Sign in" link was invisible, and
  signed out GitHub answers `review-requested:@me` with "Open (0)": the agent would have said "nothing waits
  for your review". `outline.session_lines` (outline VERSION 6) puts `# Not signed in` and that link above every
  window, outside the window budget (window breaks do not move, so old steps re-render unchanged).
- **Contract.** `finish` may carry `answer` when `blocked` (before: `complete` only). The system prompt says
  which requests need an account (own PRs, review requests, notifications, settings, code search, a sign-in page).
- **Signing in.** `webagent login` opens a visible browser at github.com/login; the person signs in (the
  read-only network block is lifted only while they do) and the cookies are saved to
  `~/.config/webagent/github-session.json` (mode 600, outside the repository). `webagent run --session`,
  `scripts/eval_tasks.py --session` (runs only tasks with `needs_session`) and `scripts/interactive.py` (uses
  the file when present; after a sign-in request it offers to sign in in its window and rerun) read as that user.
  Pages are still read-only. The browser refuses to type into any password input (aria-hidden did not hide the
  login page's password box from the snapshot).
- **Training stays public.** Episodes run with a session are marked `signed_in` and `data build` refuses them.
  Demos: `scripts/generate_signin_tasks.py` (g7-*: 92 "my …" requests that finish at once on the
  `# Not signed in` header, 23 code searches that finish on the "Sign in to search code" wall); the six g2
  code-search refusals now ask to sign in too. Eval: `tasks/eval/signin-*.json` (4) and `refuse-code-search`,
  judged by status plus a sign-in request in the answer (`expected_sign_in`).

## How UC5/UC6 are taught (phase 3, signed in)

The user chose their own private repository, `nerdyfactory/nerdyfactory.site`, for signed-in training data
(2026-12-11). `webagent.data.SIGNED_IN_REPOS` lists it: a signed-in episode is training data only if every
page is inside that repository or a code search scoped to it (`repo:` and no `org:`/`user:`); any other
signed-in episode is refused as before. `scripts/generate_session_tasks.py` (g8-*, group `nerdyfactory`,
which lands in train without moving any other group's split):

- UC5, 24 demos: the repository's pull request search with an `@me` qualifier (review requests, reviewed by,
  authored, involves, assigned, my open) → extract → finish with the count and links, or "No … : the
  search finds none" on "No pull requests matched your search".
- UC6, 70 terms (camelCase/kebab/snake identifiers in 1–3 files): code search scoped to the repository →
  finish naming every matching file with a link to its first match. 89 of 94 demos verified; dropped: 2
  whose results ran past one view, 3 where code search skips minified vendor files the judge greps.
- Eval: `tasks/eval/uc5-*` (6, other phrasings) and `uc6-*` (6 other terms, each checked answerable),
  judged live with `gh` (`expected_pr_search`, `expected_code`). Run with `--session`.
- The terms are the repository's content, so `tasks/github/g8-*`, `tasks/eval/uc6-*` and the plans
  (`data/raw/gen8-plans.json`) stay out of git; the generator rebuilds them from `data/raw/gen8-site.json`.
- v22 baseline: UC5 0/6 (signed in, it still answered "no one is signed in": the g7 demos only ever showed
  "my …" requests with the signed-out header), UC6 0/6. Risk to watch in v23: with one repository the
  model may key on the repository name instead of the header.

## Status

| Version | Date | UC1 | UC3 | UC8 | UC2 | UC4 | Existing 27 | Notes |
|---|---|---|---|---|---|---|---|---|
| v17 | 2026-12-07 | 1/8 | 0/6 | 5/8 | | | 25/27 | trained before this plan; UC1 extracts issues as repositories, UC3 never filters by merge date |
| v18 | 2026-12-07 | (2/8) | (0/6) | (6/8) | | | (25/27) | **not v18**: `train_and_select.sh` also scored v17's leftover checkpoint-964 and exported it, so this measured v17's weights with the new prompt. v18's own checkpoints were overwritten by v19's (only its final step remains) |
| v19 | 2026-12-08 | 7/8 | 6/6 | 8/8 | 0/6 | 0/6 | 26/27 | **phase-1 bar met** (UC 21/22). Misses: werkzeug without an owner → guessed `github.com/werkzeug` and answered from GitHub-wide search; a 404 repo page finished `complete` instead of `failed`. Phase 2 (no `note` yet): UC2 answers miss the tag/URL or paraphrase; UC4 loops or extracts repositories. +568 g3b demos: UC 32 % of 6027 rows; checkpoint-1080 picked from its own checkpoints only |
| v20 | 2026-12-09 | 7/8 | 6/6 | 8/8 | 6/6 | 6/6 | 22/27 | **phase 2 learned** (UC 33/34), **existing regressed** (v19 26/27). New misses: excalidraw-prefix dropped one name; commit list extracted 20 of "first 10"; changed-files extract used a non-link ref; code search clicked the same sign-in link 30 times instead of `blocked`; "poetry-core" guessed `pallets/poetry-core` then scrolled. refuse-missing-repo now passes; werkzeug without owner still fails. checkpoint-780 (all 18 validation steps exact). Rescored after fixing stale answers (vite v8.4.2, issue #3928 title edited) and UC3's window (GitHub's `@today` lags the UTC date part of the day) |
| v20b | 2026-12-09 | 7/8 | 6/6 | 8/8 | 6/6 | 5/6 | 25/27 | **phase-2 bar met** (UC2+UC4 11/12, all UC 32/34): v20's final checkpoint-1798 instead of the selected 780 (validation can't tell them apart: 1798 is also 18/18). The v20 regressions are gone except the two name filters: excalidraw-prefix misses `excalidraw-libraries`, remix-run-react misses one name and adds `agent-skills` (both repeat on rerun). uc4-poetry-core failed once and passed on rerun (the failed run's note linked poetry-core's release before opening it, and `check_note` rejected it). werkzeug without owner still fails |
| v21 | 2026-12-10 | 7/8 | 6/6 | 8/8 | 5/6 | 6/6 | 26/27 | **best so far, 58/61; phases 1 and 2 both met with existing back at v19's 26/27**. checkpoint-1920, selected on the new 94-row validation (later checkpoints score 97–98 %, earlier 90–95 %, so selection now separates them). +111 g5 ownerless demos, +106 name-filter demos. werkzeug now finds pallets/werkzeug by search (was guessing github.com/werkzeug) but searched "multipart parsing" (0 open) instead of "multipart" (1) and answered no. remix-run-react and uc4-poetry-core now pass. New miss uc2-react-router: the release body is only "See the changelog…" and the answer listed made-up section headings. excalidraw-prefix still misses `excalidraw-libraries` |
| v22 | 2026-12-10 | 7/8 | 5/6 | 8/8 | 6/6 | 6/6 | 26/27 | **UC7 7/7 (v21 0/7) and sign-in 5/5 (4 `signin-*` + refuse-code-search; v21 had no sign-in answer); all 72: 69/72, the 61 kept at 58/61**. checkpoint-1860 (validation exact 97.7 %, 132 rows). +361 g6 UC7 demos, +115 g7 sign-in demos, `# Not signed in` header in every outline. Rescored after refreshing two volatile answers (vite released plugin-legacy@8.2.5, click got 6 commits on 12-09/10): vite-releases-page1 then passes. Misses: list-click-commits-first10 skips `7a81527` because the outline folds it away (a "Commits on Dec 9" group with only 2 commits is under the 3-sibling list threshold, so the second commit lands in `… 14 more lines in this item`; outline bug, not the model); uc3-remix-since extracted all 36 merged PRs over 2 pages but finished without the count answer (v21 answered on a 1-page window); werkzeug still searches "multipart parsing" and answers no. uc2-react-router passes again. `select` segfaulted on exit after writing selection.json, so the adapter copy and GGUF export were run by hand |
| v23 | 2026-12-15 | 8/8 | 6/6 | 8/8 | 6/6 | 6/6 | 26/27 | **all 72: 71/72 (v22 69/72); signed in UC5 5/6, UC6 3/6 (v22 0/6, 0/6)**. checkpoint-1620 (validation exact 95.7 %, 139 rows). +89 g8 signed-in demos (UC5/UC6 on the user's private repo), outline v7. First run 67/72: vite published v8.4.3 and create-vite@9.4.1 on 12-14, so nav-vite-latest-release and vite-releases-page1 answered today's page against stale answers (refreshed, both pass); nav-click-core-py (stale element ID) and uc7-excalidraw-package (click timeout) were runtime errors and pass on a rerun. v22's misses are fixed: click commits (outline v7), werkzeug (retries one word), uc3-remix-since (count over 2 pages). Miss: ask-vite-latest-tag answers v8.4.0 from the repo page's latest commit `release: v8.4.0` instead of the releases (v8.4.3 came from another branch). Signed in: uc5-involves searched `author:@me` (3 of 8 PRs); uc6 code-2/3/6 searched `type=repositories` without `repo:` and clicked the same result until the step budget ran out |
| v24 | 2026-12-15 | 7/8 | 6/6 | 8/8 | 6/6 | 6/6 | 27/27 | **all 72: 71/72 (v23 71/72); signed in 11/12: UC5 6/6, UC6 5/6 (v23 5/6, 3/6)**. Warm start from the v23 adapter (`configs/train-continue.json`: 574 new g9/g10 rows + 5740 replayed, 1 epoch, lr 1e-4, ~4.5 h instead of 12.5 h); checkpoint-780 (validation exact 96.5 %, 141 rows). ask-vite-latest-tag now answers v8.4.3 from the releases. Regression: uc1-click-make-context fills `e999` where the issue search box is `e899` (one wrong digit in the element ID; the same on a rerun, v23 passed). Signed in: uc5-involves fixed; uc6-code-3 still searches GitHub-wide (`type=code` without `repo:`) and answers with the global count |
| v25 | 2026-12-15 | 6/8 | 5/6 | 8/8 | 6/6 | 6/6 | 26/27 | **not adopted: all 72 68/72 (v24 71/72); signed in 12/12**. Warm start from v24 (457 added + 4570 replayed, 629 steps). Selected checkpoint-120 (validation exact 96.0 %, 150 rows; checkpoint-629 95.3 %). Term-first code search fixed uc6-code-3. uc1-click-make-context still wrote a wrong ID (`e900` for `e899`); new misses uc1-vite-hmr-css (linked an issue not on the page), uc3-remix-since (extracted a non-link ref after 25 of 50), remix-run-react (6/8). checkpoint-629 (v25b): 68/72 (fixes uc1-click-make-context; misses uc3-remix-since, remix-run-react 7/8, vitejs-docs 3/7, nav-vite-latest-release runtime error), signed in 10/12. A second warm start lost kept tasks, so v26 trains from scratch on the same data |
| v26 | 2026-12-16 | 7/8 | 6/6 | 8/8 | 6/6 | 6/6 | 27/27 | **adopted: all 72 71/72 (v24 71/72); signed in 12/12 (v24 11/12)**. From scratch on the v25 data (2 epochs, 2534 steps, ~13 h); checkpoint-1320 (validation exact 96.0 %, 150 rows; nothing later beat it). First run 67/72: vite published v8.4.4 on 12-15 and click went from 76 to 77 open issues, so ask-vite-latest-tag, nav-vite-latest-release, vite-releases-page1 and ask-click-open-issues were scored against stale answers (refreshed from the API, all 4 pass on a rerun). v25's misses (uc1-vite-hmr-css, uc3-remix-since, remix-run-react) are fixed. Miss: uc1-click-make-context fills `e999` where the issue search box is `e899`, the same wrong digit as v24 and again on a rerun; the 60 g11 demos did not fix it |
| v27 | 2026-12-18 | 7/8 | 5/6 | 8/8 | 6/6 | 6/6 | 26/27 | **adopted: all 85 public 80/85 (v26 on the same 85: 73/85); kept 72: 69/72 (v26 71/72); new 13 (`recent-*` lists without a count, `bare-*` repositories named without their owner): 11/13 (v26 2/13); signed in 11/12 (v26 12/12)**. From scratch on the v25 data + 266 g12 demos + 31 re-recorded g5 (11,255 rows), with the last 5 actions in the prompt (run with history, the default from now on) and a stop on the third identical action on the same page; checkpoint-2640 (validation exact 96.9 %, 193 rows). Every miss repeats on a rerun. Regressions from v26: excalidraw-prefix skips `excalidraw-libraries`; uc1-werkzeug-multipart answers no after one search (v26 retried with one word); uc3-remix-since stops after 2 of 4 pages (50 of 78 merged PRs; v26 read 3 pages, 64, when there were fewer); uc5-authored searches `involves:@me` instead of `author:@me`. New misses: bare-website-commits from the pallets page navigates to `/pallets/commits` instead of clicking `website`; bare-history-about (not on the page) navigates to `/orgs/remix-run/history` instead of searching the organization's repositories |
| v28 | 2026-12-19 | 8/8 | 6/6 | 8/8 | 6/6 | 6/6 | 27/27 | **adopted: public 84/85 (v27 80/85); kept 72: 72/72 (v27 69/72, v26 71/72); new 13: 12/13 (v27 11/13); signed in 12/12 (v27 11/12)**. From scratch on the v27 data + 302 g13 demos (12,835 rows), with short per-view element IDs (e1, e2, … instead of aria refs up to e1300; the largest ID in the training answers is now in the e70s); checkpoint-2460 (validation exact 97.9 %, 240 rows). All six v27 misses pass except one: bare-website-commits clicks `website`, uc1-werkzeug-multipart retries with one word, uc3-remix-since reads all 4 pages, uc5-authored searches `author:@me`, excalidraw-prefix gets all 13. Miss (same on a rerun): bare-history-about now searches the organization and opens remix-run/history, but scrolls past the About (window 1) to window 2 and answers with the line `150 lines above (scroll up)` |
| v29 | 2026-12-20 | | | | | | | **not adopted: public 81/85 (v28 84/85); signed in 12/12**. v28 data with syn, gen, g3b, g4 and g6 cut to 35 % of their training episodes (`scripts/make_subset_episodes.py`, 12,835 -> 8,554 rows, about 14 h instead of 20.5 h); checkpoint-2140 (validation exact 96.7 %, v28 97.9 %). New misses, same on a rerun, all in the cut families: excalidraw-prefix (extracts 9 of 13), list-vitejs-projects (extracts a non-project link), uc2-react-router (malformed JSON after the first navigate). bare-history-about still fails and now makes up a description. v28 stays served |
| v30 | 2026-12-21 | | | | | | | **not adopted (on par): public 83/85 counting ask-click-open-issues, whose expected count went stale (77 -> 78; the model read 78 off the page, task updated), v28 84/85; signed in 12/12**. v28 data with g3b, g4 compare and g6 cut to 60 % (syn, gen, g4 release kept whole): 11,576 rows, 2,894 steps; died at step 1790 on a GPU MMU fault (Xid 31) and resumed from checkpoint-1740 (`configs/train-resume.json`); checkpoint-2400 (validation exact 97.5 %). The v29 misses are back except excalidraw-prefix, which again skips excalidraw-libraries (as v27 did). bare-history-about still fails (answers with the star counts). v28 stays served |
| v31 | 2026-12-23 | | | | | | | **adopted: new `page-*` (questions about the open page, eval organizations) 10/10 (v30 2/10); previous public 85: 83/85 after refreshing three vite tasks whose answers went stale (v8.4.5 released 2026-12-21: the model answered v8.4.5 and extracted the releases page exactly), v28 84/85; signed in 12/12**. v30's episodes + 275 g14 demos (12,059 rows) with outline VERSION 8 (repository tabs pinned above every window); died at step 1726 on a general protection fault in libpython and resumed from checkpoint-1680; checkpoint-3016 (validation exact 98.3 %). Regression from v28: uc2-react-router answers with the release page's headings and buttons ahead of the notes. bare-history-about still fails (paraphrases the About text) |
| v32 | 2026-12-24 | | | | | | | **adopted: the 27 g15 tasks (home, up, last, prcommits, what, named, missing) 26/27 (v31 15/27, scored before the answer fixes below); `page-*` 10/10 (v31 10/10); previous public 85: 83/85 (v31 83/85); signed in 12/12**. v31's episodes + 537 g15 demos (13,267 rows); checkpoint-3318 (validation exact 97.5 %, 277 rows). First scored 23/27 on the new tasks: prcommits-2 and last-3 had stale answers (both PRs changed after the tasks were written) and what-3 expected Markdown backticks the page does not show; the three answers were fixed and the saved episodes rescored. v31's misses uc2-react-router and bare-history-about pass. Misses: ask-vite-latest-tag answers v8.4.0 from the repository page instead of v8.4.5 (same on a rerun; v31 was right); uc4-poetry-core left poetry's latest release unknown (passes on a rerun, counted as a miss); named-4 opens PR 13151 instead of 13125 (same on a rerun; 13125 is no longer on the first page of the list, so the model should have searched) |
| v33 | 2026-12-25 | | | | | | | **not adopted: the 28 g16 tasks (runs, tab, workflow, tag, missingpr) 28/28 (v32 11/28), but previous public 85: 82/85 (v32 83/85) and g15 25/27 (v32 26/27); `page-*` 10/10; signed in 12/12**. Warm start from the v32 adapter (1,251 added + 12,510 replayed rows, 1,721 steps, lr 1e-4); checkpoint-1200 (validation exact 98.2 %, 277 rows). Seven answers had gone stale or were ambiguous (vite v8.4.6 and v8.5.0-beta.0, two new pallets/click commits, 77 open click issues, a new commit on poetry PR 11381, several react-router commits with the same title) and were refreshed before rescoring the saved episodes. Misses, all the same on a rerun: excalidraw-prefix extracts 1 of 13, uc2-flask writes malformed JSON after the first navigate, what-3 describes a linked commit instead of the issue (v32 passes these three on the same day's pages); bare-history-about and named-2 fail with v32 too on that day's pages. v32 stays the adopted version; v34 trains from scratch on the same data (14,421 rows) |
| v34 | 2026-12-26 | | | | | | | **adopted (2026-12-28): g16 27/28 (v32 11/28); previous public 85: 83/85 (v32 83/85); g15 25/27 (v32 26/27 on 12-24, 25/27 rerun on 12-26); `page-*` 10/10; signed in 12/12 (v32 12/12), measured on 2026-12-28 after a new login because the saved GitHub session had expired on 2026-12-25**. From scratch on the v33 data (14,421 rows, 3,606 steps); checkpoint-2880 (validation exact 97.8 %, 277 rows). `webagent select` died on a GPU error (Xid 69) after 53 of 61 checkpoints; the other 8 (steps 60 and 600-960) scored at most 88.4 % in the training-time eval on the same rows. ask-click-open-issues was refreshed (77 -> 78). v33's misses excalidraw-prefix (passes only on the rerun: the first run added svg-to-excalidraw, counted as a miss), uc2-flask, what-3, bare-history-about and named-2 are fixed or improved. Misses, the same on a rerun: search-poetry-core-releases searches the pallets organization and gives up; last-3 opens the first commit listed instead of the last; missing-1 fills an element that is not an input; missingpr-2 opens PR 13144 instead of 13126 |
| v34 + outline VERSION 10 | 2026-12-28 | | | | | | | **same model, every navigation menu outside `main` shown (except Global, Breadcrumbs, Footer): all public 153/158 (VERSION 9 on the same day 149/158); the 8 new `archived-*` tasks 8/8 (VERSION 9 4/8), the other 150 unchanged at 145/150; signed in 12/12**. From a console miss: the repository-list filters (Archived, Forks, …) sat outside `main`, so the model made up `?type=archived`, which GitHub ignores. Pinning only that menu scored the same 153/158; organization tabs have no task of their own yet. Data must be rebuilt for the next training run. list-click-commits-first10 counts as a miss in all of these, but its answer was stale (the model listed exactly the 10 newest commits; answer refreshed afterwards, so 154/158 and 150/158). Still missing: excalidraw-prefix, last-3, missing-1, search-poetry-core-releases. Known gaps from the console: "check Archived repositories" on a list of several pages stops after page 1 (30 per page); a 404 page has no 404 text in the outline |
| v34 + outline VERSION 11 | 2026-12-28 | | | | | | | **same model, 15 new tasks 12/15: `notfound-*` 4/5 (VERSION 10 1/5), `filter-*` (forks, sources, templates) 5/6, `orgtab-*` 3/4**. `# Page not found (404)` heads GitHub's 404 page, and a failed finish may carry an answer (the model already wrote "… does not exist (404)", which validation rejected). Not a full rerun: of the 490 views of the VERSION 10 eval only the 404 page of refuse-missing-repo renders differently, and refuse-* pass 3/3. Misses: notfound-recover-archived gives up on a wrong URL instead of opening the right one; filter-forks-excalidraw, started inside a repository, scrolls that repository instead of opening the organization's list; orgtab-people-vitejs opens People but then extracts the people as repositories |
| v35 | 2026-12-29 | | | | | | | **adopted: all public 167/173 on the first run (v34 rerun in full the same day 166/173); signed in 12/12 (v34 12/12 on 12-28)**. By group, v35 vs v34 on 12-29: the 15 `filter-*`/`notfound-*`/`orgtab-*` tasks 15/15 vs 12/15; previous public 85: 83/85 vs 83/85; g15 24/27 vs 25/27; g16 27/28 vs 28/28; `page-*` 10/10 and `archived-*` 8/8 for both. last-5 was a browser error (`Execution context was destroyed`) and passed on a rerun, so 168/173 without it. From scratch on `data/processed-v35` (v33 data + 548 g17 episodes, 15,998 rows, 4,000 steps, outline VERSION 11); checkpoint-3000 (validation exact 97.8 %, 277 rows; 16 checkpoints from 3000 on score 97.8 %). Only v35 passes: excalidraw-prefix, last-3, search-poetry-core-releases, notfound-recover-archived, filter-forks-excalidraw, orgtab-people-vitejs. Only v34 passes, and v35 misses them again on a rerun: uc2-react-router copies the version heading instead of the one-line note (a changelog link); bare-history-about answers with the language percentages instead of the description; named-5 scrolls two windows, searches the commit list with `?q=` and opens an unrelated commit; tab-3 lists only the two pinned issues, not the newest. Both miss named-2 (opens PR 11428 instead of 11366) |
| v36 | 2026-12-31 | | | | | | | **adopted: all public 178/185 (v35 rerun in full the same day 171/185); signed in 12/12 for both**. By group, v36 vs v35 on 12-31: the 12 g18 tasks 10/12 vs 5/12 (`later-*` 3/4 vs 0/4); the previous public 173: 168 vs 166. From scratch on `data/processed-v36` (v35 data + 463 g18 episodes, 17,794 rows, 4,450 steps); checkpoint-4080 (validation exact 98.2 %, 277 rows). The answer check now treats `%40` and `@` in URLs as equal: notes-2 passes for v36 (177 before), no v35 score changes. Only v35 passes: excalidraw-prefix (v36 leaves out excalidraw-libraries, excalidraw-vscode and excalidraw-libraries-server, all on the page; same on a rerun) and last-3 (browser error `Execution context was destroyed`, counted as a miss, passes on a rerun; `Browser.observe` now observes again). Both miss: named-2 (v36 pages through the search until the step budget), bare-history-about, about-2, uc4-pallets-three (pallets/werkzeug has no open pull request, so its tab shows no number, and both models write 4) and later-4 (ambiguous: the instruction fits two commits, and v36 opens the other one) |

After v22: outline VERSION 7 renders a short list inside an item (a day with 1–2 commits) as items, so no commit is folded into "… N more lines". The old rendering had also taught the skip: 6 of 23 g2 commit-list demos (biomejs, buzzvil, drizzle-team, toss, trpc, woowabros) missed a hidden commit and were re-recorded (6/6 verified). `data build` re-renders 398 train and 13 validation rows differently; it takes effect from v23.

After v23: g10 adds 143 signed-in demos on the same repository: 8 new phrasings for each of the 6 UC5 kinds (48) and the 95 code-search terms g8 left unused, with 8 more phrasings (eval phrasings and terms stay held out). v24 continues from the v23 adapter (`configs/train-continue.json`: the g9 and g10 rows plus 10× replayed rows, 1 epoch, lr 1e-4) instead of a 12.5 h run from scratch.

After v24: v25 continues from the v24 adapter. (1) Code search puts the term first (`q=TERM repo:OWNER/NAME`): with `repo:` first, v24 wrote `q=repo` for a term beginning with "repo" and dropped the qualifier; the g8/g10 code demos were re-recorded (146 verified, 2 failed and rejected). (2) g11: 60 UC1 demos that start on the repository page, click Issues, then fill the issue search box (element IDs e600–e1300 instead of the e2xx of a page opened at /issues; 418 of the 527 issue-search fills in v24's data were e2xx). Continue set: 457 added + 4570 replayed.
