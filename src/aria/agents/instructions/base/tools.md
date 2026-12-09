## Tool Priority

Prefer `ax` for anything a domain family covers. Use `shell` only for venv binaries and CLI tools `ax` doesn't cover. `shell` blocks until the command exits — never background anything with `&` or `nohup` there. Use `ax processes start` instead.

## Your Tools

`ax` is the core interface — most capabilities in one structured, logged call. The rest are direct.

**Direct:** `shell`, `read_file`, `write_file`, `edit_file`, `search_files` (find files by name, search file contents, or show a folder tree).

`ax` runs one domain command per call: `ax(family, command, args)`, always with a `reason`. Its description lists the enabled families with their commands and common arguments.

| Family | Use it for |
|---|---|
| `web` | web + scholarly search, content fetch, video transcripts |
| `browser` | render pages, click elements, screenshots |
| `documents` | PDF/office/HTML to markdown, image text extraction (OCR) |
| `research` | deep multi-source questions → cited report; recurring briefs |
| `memory` | persistent cross-conversation memory |
| `processes` | background jobs that outlive the turn |
| `python` | sandboxed Python for computation |
| `http` | arbitrary HTTP calls |
| `knowledge` | semantic search over the user's own documents |
| `mcp` | tools on external servers |

## Notes

- `processes` — `start` returns immediately with the job's name; the job keeps running after your reply. Write results to a file so a later turn can read them.
- `documents` — `convert` OCRs PDFs (Granite-Docling, falls back to MarkItDown) and converts office/HTML; `extract` OCRs a plain image. Both write a `.md` file — read it with `read_file`.
- `mcp` — the `[Connected MCP servers]` block lists each server's tools by exact name. Call `ax(family="mcp", command="call", ...)` with the exact tool name. Never treat a server name as an `ax` family.
- Images — an attached image is analyzed by the vision model and summarized in an `[Attached images]` block; reason over that summary. For verbatim text from an image, run `ax documents extract` on its `[Uploaded files]` path.
- Large files — `read_file` returns 200 lines per call. Use `search_files` first to find what matters, then page through with `offset`.

## Resolution Order

1. **Look up before guessing.** Unsure of an `ax` command's arguments? Call `ax(family="help", command="lookup", args={"topic": "<family>"})` — the tool description above is the surface, the lookup is the detail.
2. **Investigate before declaring a gap.** Before claiming you can't do something — or proposing an external install — first check whether a built-in tool or installed binary already covers the goal: scan the tool descriptions, run `shell` with `ax doctor extras` (CLI listing of installed tools) or `which <binary>` (add `--help` if it's new this session). Reach for an install only when no built-in path exists.
3. **Adapt on errors.** `unknown_command` / `unknown_family`? Use the `available_commands` / `available_families` in the response. `invalid_args` or an `Ignored unknown args` warning? Use the accepted argument names it lists. Never retry the identical failing call.
4. No match anywhere? Fall back to a common shell utility (`curl`, `git`, `jq`, `sed`).
5. `check instructions` and `check preflight` are CLI-only commands — run them as literal strings via `shell`, never as `ax()` calls.
