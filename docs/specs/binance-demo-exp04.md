# EXP-04.0 — cross-project evidence inventory, 2026-12-14

Offline documentation and duplicate screening only. Freeze the scope before
implementation. No new market tests, future observations, trading permissions,
credentials, service state, model or policy changes. Neither project may
inherit another project's admission. Claude is read-only.

1. Take the union of Claude docs/audit/results/already_tried_{trader,signal_bot}
   in main checkout and reviewed worktree plus trader/runtime/already_tried.
   Merge identical JSON events within a track, retain every origin and line.
   Never merge on a short hypothesis code or silently discard amendments.
   Preserve raw stage and note. Keep experiment trial disclosures separate.
2. Inventory JSON evidence by path and SHA256 from the two Claude audit
   directories, Claude trader experiment directory and the GPT phase
   review. Flag invalid and superseded runs; no inference from filenames.
   Missing inputs stop the build. Same name with different bytes is reported.
3. Index GPT research by study family and explicit input link, including
   pre-EXP diagnostics, EXP-01, EXP-02 H01–H17 and EXP-03. Distinguish
   registrations, descriptive and negative evidence. Report counts by unit
   (events, rules, files and studies are different). Crosswalk comparable
   questions manually, recording non-equivalence and conditions to reopen.
4. Produce reviewable local CSV, JSONL and manifest under .runtime/exp04.
   Include source lines, digests and stage counts. No raw data in Git.
   Verify G3A train versus test and FC robustness directly in results.
   Do not treat a positive offline number as a deployable edge. No automated
   strategy selection. No new test before a distinct data source or mechanism,
   an economic threshold, prospective design, power and operator scope.
