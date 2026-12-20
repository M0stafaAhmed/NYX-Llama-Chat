# NYX Development Architecture Contract

Operator baseline · 20 December 2026 · [Reviewed revision](https://github.com/M0stafaAhmed/NYX-Llama-Chat/tree/611a17b7287d9c01270e4df2676e4a1e674559e5/ui/apps/chat)

This contract governs the existing six phases. It specifies required behavior. Only the operator can change a verdict after using NYX. Record engineering results separately and preserve earlier verdicts with their dates.

> Accepted means I used it and it held.

| Phase | Operator verdict | What the operator observed or still needs |
| --- | --- | --- |
| 1 · Workstation Foundation | Accepted | Profiles apply, settings persist and native chat remains undisturbed. Preserve these behaviors. |
| 2 · Model and Knowledge Management | Partial | Resources load. Show whether selected material reached the model in this conversation. |
| 3 · Cognitive Engine | Partial | Model and checkpoint load. Show the method chosen for a live turn or an explicit decision to choose none. |
| 4 · Training Laboratory | Partial | The operator's gate is met. Drafts cannot be recalled and the displayed figures cannot be verified. |
| 5 · Evaluation Laboratory | Inconclusive | No independent parent comparison exists. Hold while Phase 4 remains open. |
| 6 · Runtime and Production | Not assessed | The dedicated section is a placeholder. No operator assessment exists. |

## Ownership and boundaries

The workstation owns saved preferences and drafts. The runtime owns observations from a specific request. The dataset loader owns applied assignments. The evaluator owns measured counts and comparison results. The interface displays their evidence and labels missing observations explicitly. Only the operator owns acceptance.

Keep the native chat entry and full NYX shell consistent wherever they show the same state. Neither surface may infer execution from saved settings, a selected ID, a prior report or a successful process exit. Preserve native chat without requiring the optional NYX services.

## Track A · Live integration, Phases 2 and 3

Trace one ordinary conversation turn across the chat service and runtime. Associate evidence with the conversation, turn, request attempt and effective model. A retry has its own evidence. Discard stale observations when switching conversations. Keep source text and prompt bodies out of persistent diagnostic records by default.

| Boundary | Required observation | Failure behavior |
| --- | --- | --- |
| Knowledge manager → chat request → model runtime | Identify the selected source and revision, the material included by reference and whether the runtime received it in the effective input. | Distinguish disabled, no material found, omitted, sent but unconfirmed, received and unavailable. A generated answer alone cannot prove receipt. |
| Cognitive manager → decision runtime → chat | Identify the checkpoint actually used and the returned method ID or IDs, or an explicit empty decision. Show delivery separately from selection. | Disconnected, skipped, failed and unknown must never display as a successful empty decision. Preserve the reason when available. |

**Operator check for Phase 2.** Use a harmless document with a unique phrase. Compare separate conversations with the source enabled and disabled. Inspect the actual input evidence for both. A registry badge or an echoed phrase alone is insufficient.

The evidence must be observable outside the interface. A panel that the same change introduces cannot certify itself.

**Operator check for Phase 3.** Inspect a live decision and an explicit no-method result. Disconnect the service and confirm that the interface reports the difference. An imported report cannot satisfy this check. Whether a selected method is appropriate or improves an answer remains a separate evaluation question.

The evidence must be observable outside the interface. A panel that the same change introduces cannot certify itself.

## Track B · Experiment integrity, Phases 4 and 5

### Phase 4 · Recoverable drafts

The training store owns a saved draft by stable ID. Selecting an item in history currently changes the selection. Reopening must also restore the editable name, dataset IDs, base checkpoint, output path and every saved hyperparameter, including both seeds. Preserve existing manifests and completed job history.

- Save only after validation. Report storage failure visibly and preserve the previous saved version.
- Reopen without starting any job. Protect unsaved edits before replacing the form. Clear obsolete preview results.
- Keep unresolved references visible and actionable. Never substitute a default checkpoint or dataset silently.
- Distinguish updating the existing draft from saving a separate copy. A copy has a new ID.

**Operator check.** Save two distinct drafts, restart the browser, reopen each and compare all fields. Edit one, save, reload and confirm the other is unchanged. Repeat with a missing reference and a failed save. No training is necessary.

### Phase 4 · Round 4 obligations

Preserve the agreed order for experimental work. Draft recovery is independent of these checks.

1. **WP-01 · Catalog.** Remove unconditional drift classification. Keep the catalog fingerprint as provenance only. Preserve validation of malformed inputs.
2. **WP-02 · Validity.** Declare required partitions and check presence, nonempty membership and scorable examples before optimization. Each failure must exit nonzero by default. An explicit override may allow completion while retaining `not_evaluated` and prohibiting validation. Record training completed, evaluation completed, evaluation passed and checkpoint validated separately.
3. **WP-03 · Accounting.** For every partition record `loaded_examples`, `eligible_examples`, `scored_examples`, `skipped_examples`, `generated_pairs` and `scored_pairs`. Show skip reasons and distinguish examples from pairs. Zero scored examples cannot satisfy a required partition.
4. **WP-03b · Display.** Separate requested settings from applied results. Display split origin, effective seeds, ignored options, record counts and the measured fraction with its numerator and denominator. Show unavailable for an undefined fraction. Bundle assignments and explicit JSONL partitions must be visible when they supersede generation. A training seed change must not imply a changed holdout.
5. **WP-04 · Provenance.** Before any future experiment record parent identity, trainer and runtime evaluator fingerprints, dataset and partition fingerprints, catalog fingerprint, training and selection configurations, and known historical exposure. Mark unknown exposure explicitly. Link reported values to the immutable run record.

**Operator check.** Reconcile preview figures against known assignments, including a requested ratio different from the actual split. Inspect counts and statuses against their underlying records. Keep structural preview results separate from live outcomes. A passing preview alone cannot establish a successful evaluation.

### Phase 5 · Dependency and evidence

Phase 5 cannot advance until the operator accepts Phase 4. WP-05 remains blocked. This contract authorizes no training run.

An independent comparison requires a candidate and its identified parent measured on the same isolated examples with documented exposure. The parent must never have seen the evaluation data, and the candidate must not have trained on it. Repartitioning historical data cannot establish independence for v0.4. Neither fresh independent data nor a suitable documented parent has been established at baseline.

Keep the comparison inconclusive when independence is unknown. Show coverage, paired measurements, exclusions and uncertainty. Preserve the original comparison, ablation and promotion requirements. Never promote automatically from completion or an unsupported improvement claim.

## Evidence and change control

An accepted phase reverts to Unverified if its operator check no longer passes on the current revision.

For each change record the revision, affected files and lines, requirement, regression test, failure on the prior version, observed result on the new version and remaining limitations. For WP-02 include exact commands and observed exit statuses for missing, empty, zero-scorable and explicitly overridden inputs. Mark unexecuted checks as unverified.

Record operator observations separately with date, environment, expected behavior, observed behavior and explicit verdict. Keep the December 20 baseline intact. Append later decisions only when the operator issues them. Tests, commits and CI cannot change this table automatically.

## Engineering checkpoint · 20 December 2026 · Recoverable drafts

**Implemented, pending operator check. Phase 4 remains Partial.** Work stopped here. Track A is next and has not started. WP-01 through WP-04 remain pending. Phase 5 and WP-05 remain blocked.

[Implementation and diff](https://github.com/M0stafaAhmed/NYX-Llama-Chat/commit/6ec1d7a66a53ed871182d9a9c81b18963cd73b8e) against [prior revision](https://github.com/M0stafaAhmed/NYX-Llama-Chat/tree/90d9824d679e61f22b7eaa90dff07d0d215a1ae5). Paths below are relative to ui/apps/chat at the implementation revision.

| Requirement | Changed source and lines | Regression evidence |
| --- | --- | --- |
| Validate before publishing, retain saved data on refused writes | src/lib/stores/nyx-training.svelte.ts 56–90, 116 and NyxTrainingManager.svelte 164–174 | Client tests 78–89 and 124–138 |
| Restore fields, isolate updates and copies, protect edits and clear stale previews | src/lib/components/app/chat/ChatScreen/NyxTrainingManager.svelte 115–174, 217–265, 283–326, 397–401, 694–707, 737–747, 862–867 | Client tests 90–123 |
| Recover dangling references and preserve history | src/lib/utils/nyx-training.ts 239–263 and NyxTrainingManager.svelte 585–587, 723–731 | Client tests 139–154 plus manifest round trip |

[Client tests](https://github.com/M0stafaAhmed/NYX-Llama-Chat/blob/6ec1d7a66a53ed871182d9a9c81b18963cd73b8e/ui/apps/chat/tests/client/nyx-drafts.svelte.test.ts#L78-L154) ran in an isolated harness. All five failed against the prior revision (exit 1). Three stopped at the missing Reopen control. The other two exposed a failed write changing memory and a missing dataset losing loaded history. All five and 13 existing unit tests passed on the new revision (exit 0).

The isolated Vite component build and Svelte check passed with published Llama UI 0.7.0. Chromium with a temporary profile and synthetic manifests exercised two drafts across restart, edit isolation after reload, legacy fields, export and reimport, completed history, refused storage and explicit reference repair. The external services were substitutes. Full application build, Windows installation and operator acceptance remain unverified. No training ran.
