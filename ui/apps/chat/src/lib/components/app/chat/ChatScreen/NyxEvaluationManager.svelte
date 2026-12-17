<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Download, Play, Square } from '@lucide/svelte';
	import { onMount } from 'svelte';
	import {
		cancelNyxEvaluation,
		getNyxEvaluationStatus,
		startNyxEvaluation,
		type NyxEvaluationRuntime
	} from '#lib/services/nyx-evaluation.service.ts';

	let runtime = $state<NyxEvaluationRuntime | null>(null);
	let error = $state('');
	let busy = $state(false);
	let cases = $derived(Array.isArray(runtime?.report?.cases) ? runtime.report.cases : []);
	let passed = $derived(
		cases.filter((item) => item && typeof item === 'object' && item.relevance_check === 'PASS')
			.length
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

	function downloadReport() {
		if (!runtime?.report) return;
		const url = URL.createObjectURL(
			new Blob([JSON.stringify(runtime.report, null, 2)], { type: 'application/json' })
		);
		const link = document.createElement('a');
		link.href = url;
		link.download = 'nyx-cognitive-evaluation.json';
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
	<div class="flex flex-wrap items-start justify-between gap-3">
		<div>
			<h3 class="font-semibold">Live cognitive evaluation</h3>
			<p class="mt-1 text-xs text-muted-foreground">
				Runs the installed cognitive.py evaluator without changing checkpoint selection.
			</p>
		</div>
		<div class="flex gap-2">
			<Button
				disabled={busy || runtime?.status === 'running'}
				onclick={() => run(startNyxEvaluation)}
				size="sm"><Play class="size-icon-sm" /> Run evaluation</Button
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
					><Download class="size-icon-sm" /> Download report</Button
				>{/if}
		</div>
	</div>

	{#if error}<p class="mt-3 text-sm text-destructive">{error}</p>{/if}
	{#if runtime}
		<div class="mt-4 grid gap-2 sm:grid-cols-4">
			{#each [{ label: 'Process', value: runtime.status }, { label: 'Evaluation', value: String(runtime.report?.status ?? '-') }, { label: 'Relevance', value: cases.length ? `${passed}/${cases.length}` : '-' }, { label: 'Quality', value: String(runtime.report?.quality_status ?? '-') }] as metric (metric.label)}
				<div class="rounded-lg bg-muted/40 p-3">
					<p class="text-xs text-muted-foreground">{metric.label}</p>
					<p class="break-words font-semibold">{metric.value}</p>
				</div>
			{/each}
		</div>
		{#if runtime.error}<p class="mt-3 text-sm text-destructive">{runtime.error}</p>{/if}
		<pre
			class="mt-4 max-h-56 overflow-auto whitespace-pre-wrap rounded-lg bg-black/30 p-3 text-xs">{runtime.logs
				.slice(-80)
				.map(({ line }) => line)
				.join('\n') || 'No evaluator output yet.'}</pre>
	{/if}
</section>
