# Text optimizer golden harness

Regenerates the parity fixtures of `backend/src/omnivoice_tts_server/text_optimizer/` (the Python
port of the Genesis3 deterministic TTS pipeline, `buildDeterministicTtsFallback`) from the
unmodified Genesis3 TypeScript sources.

Reference: Genesis3 `main` at `49f33c514` (2026-12-08): Ukrainian as the third language (`uk.ts`,
docs/257) and the linear `×` pattern (Bug 1146). Earlier references: `0e1ded39e` (2026-11-26), the
first port `ac7863b35` (2026-10-15).

Needs a Genesis3 checkout of the reference commit with its `node_modules` (a separate worktree;
`record_units.mts` needs one whose sources it may temporarily instrument). Run from this folder,
`WORK` is any scratch directory, `G3` the Genesis3 worktree:

```bash
python instrument.py "$G3"                                   # wraps the ported functions (temporary)
(cd "$G3" && node "$G3/node_modules/tsx/dist/cli.mjs" "$OLDPWD/record_units.mts" "$G3" "$WORK/ts_unit_cases_raw.json" \
  tts-language-optimizer tts-language-optimizer-uk tts-language-binding tts-hint-language-detection \
  tts-text-post-processor)                                   # Genesis3 cwd: a few tests read src/ from it
git -C "$G3" checkout -- src tests                           # removes the wrappers again
python build_fixtures.py corpus "$WORK" "$G3"                # inputs.json, components.json
node "$G3/node_modules/tsx/dist/cli.mjs" gen_golden.mts "$G3" "$WORK/inputs.json" "$WORK/components.json" "$WORK"
python build_fixtures.py fixtures "$WORK"                    # writes the three .json.gz fixtures
```

- `record_units.mts` runs the TS unit tests of the ported functions and records every top-level
  call of a ported function (arguments and result) and every assertion on such a result. Tests
  that do not pass are left out. Since `49f33c514` a guard in `notation-prepass.test.ts` reads
  `src/` relative to the cwd while its file loads, so the recorder runs from the Genesis3 folder.
- `gen_golden.mts` writes `optimizeTtsTextForLanguage` and `buildDeterministicTtsFallback` for
  every input x de/en/uk x floor/final, and the per-stage component records (Markdown strip,
  binding and post-processor also for `uk`).
- A BigInt argument (`integerToUkrainianWords(21n)`) is recorded as `{"__bigint": "21"}`.
- The corpus keeps every input of the previous fixtures, so an update only ever adds cases.
  `uk_inputs.json` adds Ukrainian chat texts (docs/257 examples, dates, money, units, times, lists,
  tables, code blocks, abbreviations, Cyrillic with Latin).

Then `pytest tests/test_text_optimizer_parity.py tests/test_text_optimizer_ts_unit_cases.py`
in `backend/` shows what the Python port has to follow (a per-rule mismatch histogram).
