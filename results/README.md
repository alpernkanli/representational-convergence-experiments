# Canonical Companion Results

This directory is the committed evidence surface for the two blog posts.
Raw model weights and embedding caches remain gitignored; the small CSVs and
figures needed to inspect the claims are versioned here.

`manifest.json` records, for every entry:

- its role (`synthetic-control`, `partial-reproduction`, `stress-test`,
  `negative-result`, or `reproduction-attempt`);
- the exact generating command;
- the source-script hash;
- result-file hashes;
- known provenance limitations.

Run:

```bash
make companion         # regenerate cache-free synthetic results
make verify-results    # verify every committed source/result hash
make companion-real    # regenerate all model-backed results; heavy prerequisites
```

The result bundle is evidence, not a claim that every cited paper has been
replicated. The status and missing halves are canonical in
[`docs/reproductions.md`](../docs/reproductions.md).
