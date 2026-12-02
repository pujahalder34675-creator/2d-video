# Archive import notes

- Latest active engine: `01_main_repo_v6_ik_walk_and_4x_lips`.
- All 15 nested source ZIPs extracted into `source_snapshots/`, retaining their original paths and every file occurrence.
- The four loose original files are preserved in `original_materials/`.
- All 910 original file occurrences verified by SHA-256; 319 distinct payloads; 591 duplicate occurrences retained.
- Active root: 263 files. Older main versions supplement missing paths; latest numbered workspace versions take precedence on overlapping `assets/` and `episodes/` paths. Other workspace data is retained unmodified in its snapshot.
- 36 differing active-path version comparisons recorded; alternative bytes are preserved in `source_snapshots/`.
- The standalone workflow remains in `original_materials/`, so it does not override the active engine workflow.
- `IMPORT_MANIFEST.json` provides paths and hashes for all preserved original files and active provenance.
- No rendering or dependency execution was performed. Import completeness is verified; runtime compatibility is not. Review the existing workflows before enabling Actions.
- Git does not track empty directories; placeholders were added in 0 otherwise empty directories.
