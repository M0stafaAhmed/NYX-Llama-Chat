<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Download, Play, Square } from '@lucide/svelte';
	import { onMount } from 'svelte';
	import { NyxTrainingJobStatus } from '#lib/enums/index.ts';
	import {
		cancelNyxEvaluation,
		getNyxEvaluationStatus,
		startNyxEvaluation,
		type NyxEvaluationRuntime
	} from '#lib/services/nyx-evaluation.service.ts';
	import { nyxCognitiveStore, nyxTrainingStore } from '#lib/stores/index.ts';

	let runtime = $state<NyxEvaluationRuntime | null>(null);
	let error = $state('');
	let busy = $state(false);
	let baselineCheckpointId = $state('');
	let candidateJobId = $state('');
	let threads = $state(4);
	let candidates = $derived(
		nyxTrainingStore.config.jobs.filter(
			(job) => job.status === NyxTrainingJobStatus.COMPLETED && job.outputPath
		)
	);

	function record(value: unknown): Record<string, unknown> | null {
		return value && typeof value === 'object' && !Array.isArray(value)
			? (value as Record<string, unknown>)
			: null;
	}

	let comparison = $derived(record(runtime?.report));
	let baseline = $derived(record(comparison?.baseline));
	let candidate = $derived(record(comparison?.candidate));
	let delta = $derived(record(comparison?.delta));
	let candidateCases = $derived(Array.isArray(candidate?.cases) ? candidate.cases : []);
	let candidatePassed = $derived(
		candidateCases.filter((item) => record(item)?.relevance_check === 'PASS').length
	);

	async function run(action: () => Promise<NyxEvaluationRuntime>) {
		try {
			busy = true;
			error = '';
			runtime = await action();
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Evaluation action failed.';
		} finally {
			busy = false;
		}
	}

	async function startComparison() {
		const baselineCheckpoint = nyxCognitiveStore.config.checkpoints.find(
			({ id }) => id === baselineCheckpointId
		);
		const candidateJob = candidates.find(({ id }) => id === candidateJobId);
		if (!baselineCheckpoint) return (error = 'Select a baseline checkpoint.');
		if (!candidateJob) return (error = 'Select a completed Phase 4 training run.');
		await run(() =>
			startNyxEvaluation({
				baselineCheckpoint: baselineCheckpoint.path,
				candidateCheckpoint: candidateJob.outputPath,
				threads
			})
		);
	}

	function downloadReport() {
		if (!runtime?.report) return;
		const url = URL.createObjectURL(
			new Blob([JSON.stringify(runtime.report, null, 2)], { type: 'application/json' })
		);
		const link = document.createElement('a');
		link.href = url;
		link.download = 'nyx-checkpoint-comparison.json';
		link.click();
		URL.revokeObjectURL(url);
	}

	onMount(() => {
		const poll = async () => {
			try {
				runtime = await getNyxEvaluationStatus();
			} catch {
				/* Bridge may be unavailable. */
			}
		};
		void poll();
		const timer = window.setInterval(poll, 1000);
		return () => window.clearInterval(timer);
	});
</script>

<section class="rounded-xl border border-border bg-background/60 p-4">
	<div>
		<h3 class="font-semibold">Checkpoint comparison</h3>
		<p class="mt-1 text-xs text-muted-foreground">
			Runs identical cognitive cases against a registered baseline and a completed Phase 4
			checkpoint.
		</p>
	</div>

	<div class="mt-4 grid gap-3 sm:grid-cols-3">
		<label class="text-xs font-medium text-muted-foreground">
			Baseline checkpoint
			<select
				bind:value={baselineCheckpointId}
				class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
			>
				<option value="">Select baseline</option>
				{#each nyxCognitiveStore.config.checkpoints as checkpoint (checkpoint.id)}
					<option value={checkpoint.id}>{checkpoint.name}</option>
				{/each}
			</select>
		</label>
		<label class="text-xs font-medium text-muted-foreground">
			Phase 4 candidate
			<select
				bind:value={candidateJobId}
				class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
			>
				<option value="">Select completed run</option>
				{#each candidates as job (job.id)}<option value={job.id}
						>{job.name} - {job.outputCheckpointId ?? 'checkpoint'}</option
					>{/each}
			</select>
		</label>
		<label class="text-xs font-medium text-muted-foreground">
			CPU threads
			<input
				bind:value={threads}
				class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
				max="4"
				min="1"
				type="number"
			/>
		</label>
	</div>

	<div class="mt-3 flex flex-wrap gap-2">
		<Button disabled={busy || runtime?.status === 'running'} onclick={startComparison} size="sm"
			><Play class="size-icon-sm" /> Compare checkpoints</Button
		>
		{#if runtime?.status === 'running' || runtime?.status === 'cancelling'}
			<Button
				disabled={busy}
				onclick={() => run(cancelNyxEvaluation)}
				size="sm"
				variant="destructive"><Square class="size-icon-sm" /> Stop</Button
			>
		{/if}
		{#if runtime?.report}<Button onclick={downloadReport} size="sm" variant="outline"
				><Download class="size-icon-sm" /> Download comparison</Button
			>{/if}
	</div>

	{#if error}<p class="mt-3 text-sm text-destructive">{error}</p>{/if}
	{#if runtime}
		<div class="mt-4 grid gap-2 sm:grid-cols-4">
			{#each [{ label: 'Process', value: runtime.stage ? `${runtime.status} / ${runtime.stage}` : runtime.status }, { label: 'Candidate', value: String(candidate?.status ?? '-') }, { label: 'Relevance', value: candidateCases.length ? `${candidatePassed}/${candidateCases.length}` : '-' }, { label: 'Pass delta', value: typeof delta?.relevance_passed === 'number' ? `${delta.relevance_passed >= 0 ? '+' : ''}${delta.relevance_passed}` : '-' }] as metric (metric.label)}
				<div class="rounded-lg bg-muted/40 p-3">
					<p class="text-xs text-muted-foreground">{metric.label}</p>
					<p class="break-words font-semibold">{metric.value}</p>
				</div>
			{/each}
		</div>
		{#if Array.isArray(delta?.improved_cases) && delta.improved_cases.length}<p
				class="mt-3 text-sm text-emerald-400"
			>
				Improved: {delta.improved_cases.join(', ')}
			</p>{/if}
		{#if Array.isArray(delta?.regressed_cases) && delta.regressed_cases.length}<p
				class="mt-3 text-sm text-destructive"
			>
				Regressed: {delta.regressed_cases.join(', ')}
			</p>{/if}
		{#if runtime.error}<p class="mt-3 text-sm text-destructive">{runtime.error}</p>{/if}
		<pre
			class="mt-4 max-h-56 overflow-auto whitespace-pre-wrap rounded-lg bg-black/30 p-3 text-xs">{runtime.logs
				.slice(-80)
				.map(({ line, stage }) => `[${stage ?? 'evaluation'}] ${line}`)
				.join('\n') || 'No evaluator output yet.'}</pre>
	{/if}
</section>
