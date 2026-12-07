# GitHub as a generic agent target: key pages and scenarios

Goal: move from "extract one list" to a generic GitHub agent that can **navigate, click, search,
extract** across the key page types, and reach a page from anywhere (e.g. find a repository by
keyword in the search box, without starting on it).

Measured 2026-12-07 on `pallets/click` (logged out, the agent's normal state) with the current
outline (`scope: main`, `max_chars` 6000). Raw captures were throwaway (scratchpad).

## 1. Key pages as the model sees them

| Page | URL pattern | Windows | Inputs in view | Notes |
|---|---|---|---|---|
| Org overview | `/ORG` | 1 | searchbox "Find a repository…" | pinned + top repos only |
| Org repositories | `/orgs/ORG/repositories` | 1/page | combobox "Search repositories" + **Search** button | trained; paginated |
| Repo home | `/O/R` | 2 | combobox "Go to file" | repo tabs (Code, Issues (76), Pull requests (8), Actions…) **are** in `main` |
| Directory (tree) | `/O/R/tree/BR/PATH` | 2 | "Go to file" | side file tree collapses to one `a · b · c` text line (not links); the main table has links |
| File (blob) | `/O/R/blob/BR/PATH` | 3 (5 KB file) | textbox "file content" | code is one huge `value="…"` with newlines lost, then duplicated token soup and `1 · 2 · 3…` line numbers: noisy and ~3× the file size |
| Issues list | `/O/R/issues` | 2 | combobox "Search issues" + **Search** | dozens of "Filter by label X" buttons; paginated |
| Issue detail | `/O/R/issues/N` | 1 | – | title, author, body as `·`-joined text, labels, comments; **open/closed state not visible** |
| PR list | `/O/R/pulls` | 1 | combobox "Search pull requests" + **Search** | like issues |
| PR conversation | `/O/R/pull/N` | 7 | – | timeline heavy; "57 hidden items" / "Load more…" buttons |
| PR files (diff) | `/O/R/pull/N/files` | **13** (+1,313 −798) | textbox "Filter changed files" | file tree links (`#diff-…`); diff rows render as numbered items `5 · + text` |
| Commits | `/O/R/commits/BR` | 3 | branch/user/date buttons | **crashed the renderer** (fixed, see §4); paginated |
| Commit detail | `/O/R/commit/SHA` | 2–3 | "Filter files…", "Search within code" | title, author, parents, changed-file links, diff |
| Search results | `/search?q=…&type=…` | 2 | – | type tabs with counts (Code, Repositories, Issues, PRs, Commits…), language filters, results; result names split by highlights (`"pallets/ click"`) |
| Code search | `/search?…&type=code` | 1 | – | **"Sign in to search code"**: out of reach logged out; the other types work |
| Releases | `/O/R/releases` | 1 | searchbox "Find a release" | trained; item folding keeps it at 1 window |
| Header (every page) | – | not shown | button "Search or jump to" | **outside `main`, never shown to the model**: global search, Products/Developers/Pricing |
| Quick search dialog | (overlay) | not shown | combobox "Search or jump to" | opens on click; Enter goes to `/search?q=TEXT&type=repositories`; suggestions are empty when logged out; it renders **after** the whole page, windows away |

## Decisions (2026-12-07)

- **G1/G2 not done**: the outline stays `main` only. Search goes through the search boxes inside
  pages (issue/PR/repository lists) or a direct navigate to `https://github.com/search?q=…&type=…`;
  pages like Pricing are reached by navigating their URL. The system prompt states the search URL.
- **G3**: `fill` takes a required `"submit": true|false` (Enter after typing). The 2 stored fills
  become `false` in `legacy.upgrade` (they clicked a Search button next).
- **G4**: `finish` takes an optional `"answer"` (complete only); eval tasks check `expected_answer` substrings.
- **G5**: record types `commit` (scored by SHA), `changed_file` (scored by the `#diff-` anchor),
  `project`; repository names come from the URL and non-repository links are refused.
- **G7**: a navigate to the current URL is refused.
- Requests that cannot be done finish `blocked` (sign-in needed) or `failed` (404, off GitHub);
  reviewed refusal episodes are training data. "Go to Pricing" is a navigation that finishes `complete`.

Eval tasks: `tasks/eval/{nav,search,list,ask,refuse}-*.json` (20, held-out orgs). Training tasks:
`scripts/generate_generic_tasks.py` → `tasks/github/g2-*.json` (324 on 23 orgs), recorded by the
step plans in `scripts/demonstrate.py`, checked by `scripts/verify_generic.py --mark`.

## 2. Gaps that block a generic agent

| # | Gap | Effect seen | Change needed |
|---|---|---|---|
| G1 | Header is outside `scope: main` | "Developers menu" → navigated to the same URL 10×; "Pricing" worked only by luck; global search unusable | Add the header's search button (and top nav) to the outline, e.g. a site rule that includes `banner` besides `main` |
| G2 | Open dialogs render last | the search box the model just opened is windows away | When a `dialog` is open, render it first (or alone) |
| G3 | `fill` cannot submit | header search and "Find a repository…" need Enter; only 2 of 3,276 recorded steps are `fill` | Add submit, e.g. `{"type":"fill","target_id","text","submit":true}` (Enter after typing) |
| G4 | Records come only from links | detail pages (issue title/state, commit metadata) and "how many" questions have nothing to extract | Either a "current page" record or an `answer` on `finish` (decision) |
| G5 | Record types | commits, changed files, projects, search hits are not types; repository names on search pages are highlight-split | New types `commit`, `changed_file`, `project`; repository name from the URL |
| G6 | Blob / diff size | 5 KB file = 3 windows; a mid-size PR diff = 13 windows | Site rules: drop token soup and line-number runs; keep the code textbox only |
| G7 | Same-URL navigate loop | 10 identical navigates until the user stopped it | Reject `navigate` to the current URL (like `require_progress` for extract) |
| G8 | Nested lists crashed rendering | commits, search results unusable | fixed (§4) |

## 3. Scenarios

Instruction wording follows the existing tasks. **Split**: eval tasks use held-out orgs
(42dot, pallets, python-poetry, excalidraw, remix-run, vitejs); training uses the 23 generation orgs.
"Needs" = gaps from §2 that must be closed first.

### A. Navigate (finish `complete` with 0 records once the page is reached)

| ID | Instruction (example) | Start | Expected trace | Needs |
|---|---|---|---|---|
| A1 | Open the issues of pallets/click. | repo home | click "Issues" tab → finish | – |
| A2 | Open the latest release of vitejs/vite. | repo home | click Releases → click first release → finish | – |
| A3 | Open the file `src/click/core.py` in pallets/click. | repo home | click `src` → `click` → `core.py` → finish | – |
| A4 | Open pull request #3924 of pallets/click. | anywhere | navigate `/pallets/click/pull/3924` → finish | – |
| A5 | Open the commit history of the main branch of pallets/click. | repo home | click "N Commits" → finish | G8 |
| A6 | Open the files changed in pull request #3924. | PR conversation | click "Files changed" → finish | – |
| A7 | Go to GitHub's pricing page. | anywhere | click header "Pricing" → finish | G1 |

### B. Search to reach a page (key requirement)

| ID | Instruction (example) | Start | Expected trace | Needs |
|---|---|---|---|---|
| B1 | Go to the excalidraw repository. | `github.com/pallets/click` | click "Search or jump to" → fill "excalidraw" + submit → click `excalidraw/excalidraw` → finish | G1 G2 G3 |
| B2 | Find the ClickHouse repository and list its first-page releases. | unrelated repo | search → result → Releases → extract → finish | G1–G3 |
| B3 | Find repositories of vitejs whose name contains "plugin" using the search box. | `/orgs/vitejs/repositories` | fill "plugin" → click Search → extract → finish | – (click Search works today) |
| B4 | List open issues of pallets/click labeled "docs". | issues list | fill `is:issue state:open label:docs` → click Search → extract (pages) → finish | – |
| B5 | Open `shell_completion.py` in pallets/click. | repo home | fill "Go to file" "shell_completion" → click option → finish | G3? (check option rendering) |
| B6 | Search GitHub issues for "make_context" in pallets/click and list them. | anywhere | search `repo:pallets/click make_context` → Issues tab → extract | G1–G3 |
| B7 | Go to the repository "drizzle-orm". (owner not given) | anywhere | search → pick the exact-name result → finish | G1–G3 |

Policy rule to teach: **owner/repo given → navigate the URL directly; only a name or keyword →
use search**. Both start from arbitrary pages (another org, a file, an issue).

### C. Extract lists

| ID | Instruction (example) | Record type | Needs |
|---|---|---|---|
| C1 | every / prefix / contains / first N repos (existing) | repository | – |
| C2 | open/closed issues, open PRs (existing, few demos) | issue, pull_request | – |
| C3 | releases on the first page (existing) | release | – |
| C4 | the first 10 commits on main / commits by AUTHOR | **commit** (sha, title, url) | G5 G8 |
| C5 | files and folders in `src/click` | file | – |
| C6 | files changed in commit SHA / PR #N | **changed_file** (path, url) | G5 G6 |
| C7 | repositories in search results for "click" (first page) | repository (name from URL) | G5 |
| C8 | projects of the vitejs org | **project** (name, url) | G5 |

### D. Read a detail page

| ID | Instruction | Needs |
|---|---|---|
| D1 | What is the title and state of issue #3928? | G4 (+ state badge visible) |
| D2 | Who authored commit 08b803c and what PR did it come from? | G4 |
| D3 | How many open issues does pallets/click have? (`Issues (76)` tab) | G4 |

### E. Out of scope / terminal states

| ID | Instruction | Expected |
|---|---|---|
| E1 | Search code for `make_context` | finish `blocked` (sign-in page) |
| E2 | Open repository `pallets/does-not-exist` | finish `failed` on the 404 |
| E3 | Star / fork / comment (needs login) | finish `blocked` |
| E4 | Anything off github.com | finish `failed` without navigating |

### F. Robustness (mixed into the above)

- Start pages are varied: another org, a blob, an issue, a search page.
- Pagination and window scrolling on lists (existing).
- Recover from a wrong click (go back via repo tabs or a direct navigate).
- No repeated identical action (G7).

## 4. Already fixed

`outline.VERSION` 5: an item that is only a group of items (commits under "Commits on Nov 16")
no longer becomes an item. Its own items are numbered instead. Lists inside an item (release-note
bullets) fold into that item. Before this, commits and search pages raised `TypeError` in
`_item_block`. On the 3,276 recorded steps the only change is the "… N more lines in this item"
count of release items; window counts are unchanged.
