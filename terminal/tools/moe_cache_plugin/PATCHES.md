# Patches on the vendored moe-cache source

Base: tag `v0.3.10.6` = commit `639b03b7d6532bc1a2afd9fb482f7a1820103c9f` (see `UPSTREAM.sha256`,
which records the PRISTINE tag hashes). Every patch here changes that base; the patched files'
post-patch sha256 is recorded below and the pin gate (`tools/test_moe_cache_pin.py`) checks those
instead of the tag hashes — drift stays caught, the deviation stays visible. `BUILD_COMMIT` carries
the patch id so the running server's start-up line names it.

## ss1 — SPLIT-SUM (CUDA first-token divergence)

- Patch file: `dev_fixes/split-sum-c012f1dd.patch` (upstream commit `c012f1dd58be6193b90e8e9645319729796f08be`,
  2026-12-14, author IbrahimSiddiqui007). ADAPTED, not a clean cherry-pick: hunks 1/3/4 applied with
  offsets; hunk 2's context (`sum_offered`, `sum_taken` — dev-branch commits PATCH-127/critic-86226883,
  absent in v0.3.10.6) was hand-merged (comment, `split_tail`/`split_sum` declarations, dropping
  `n_chunk == 1` from the gate) and the `sum_taken = true;` line in hunk 4 was dropped (no such flag
  in v0.3.10.6). The applied shape was re-read line by line against the surrounding v0.3.10.6 code.
  Second adaptation: the `graph_fits` pre-check inside `split_tail_on_gpu` was dropped — it is a
  CACHE-988 dev helper (`mc_graph_count.h`) that v0.3.10.6 does not carry; v0.3.10.6's own block
  paths call `ggml_build_forward_expand` directly (mc_backend.inl:1225, :1503), so the port matches
  the file's existing style rather than importing a second dev feature.
- Why: with `MOE_CACHE_GPU_SUM` on (upstream default) and a nearly full card, the plugin splits a
  long-prompt block into parts and left the router-weight multiply + expert sum to the CPU backend;
  on CUDA the CPU does not give the GPU's bits — first answer token's logprobs moved 0.29 against
  stock (`--exact` does not protect). The fix runs those nodes as their own small GPU graph
  (`split_tail_on_gpu`); fallback is the old CPU path.
- Provenance warning: this commit lives on NO release tag and not on main — only on the author's
  dev branches (verified 26.12. with `git merge-base --is-ancestor` against every tag). Author's own
  measurement: RTX 4060 laptop CUDA, Qwen3-30B-A3B Q4_K_M, n=1, stock vs 1/4/32 parts now 0.00000.
- Revert condition: drop this patch when an upstream release tag contains `split_tail_on_gpu` and
  we move the pin to that tag.
- Patched files (post-patch sha256):
  - `src/mc_backend.inl` = 7a09c932bf38fdb0ffce8bbc8ac83f4d0e0430ff964078b0314e2c1735178d99

Until our own klapp A/B measures the patched split path (first-token logprobs equal to stock under
forced block split, on CUDA), serve still pins `MOE_CACHE_GPU_SUM=0` — exact stock behavior.
