<script lang="ts">
	import { onDestroy } from 'svelte';

	type Ranking = { id: string; title: string; score: number };
	type Case = {
		name: string;
		status: string;
		relevance: string;
		selected: string[];
		expected: string[];
		seconds: number | null;
		ranking: Ranking[];
	};
	type Report = { status: string; quality: string; cases: Case[] };

	const MAX_BYTES = 2 * 1024 * 1024;
	let report = $state<Report | null>(null);
	let error = $state('');
	let fileName = $state('');
	let busy = $state(false);
	let revision = 0;
	let activeCase = $state(0);
	let selectedCase = $derived(report?.cases[activeCase]);
	let passed = $derived(report?.cases.filter((c) => c.relevance === 'PASS').length ?? 0);

	function record(value: unknown): Record<string, unknown> {
		if (typeof value !== 'object' || value === null || Array.isArray(value))
			throw new Error('Invalid report object.');

		return value as Record<string, unknown>;
	}
	function text(value: unknown, max = 160): string {
		if (typeof value !== 'string' || value.length > max) throw new Error('Invalid report text.');

		return value;
	}
	function ids(value: unknown): string[] {
		if (!Array.isArray(value) || value.length > 256) throw new Error('Invalid method list.');

		return value.map((v) => text(v, 80));
	}
	function parseReport(raw: unknown): Report {
		const data = record(raw);

		if (data.schema !== 'nyx.cognitive.eval.v1')
			throw new Error('Select a Phase 1 evaluation report (nyx.cognitive.eval.v1).');

		if (!Array.isArray(data.cases) || !data.cases.length || data.cases.length > 100)
			throw new Error('Invalid evaluation case list.');

		return {
			cases: data.cases.map((entry) => {
				const c = record(entry);

				if (!Array.isArray(c.ranking) || c.ranking.length > 256)
					throw new Error('Invalid candidate ranking.');

				const ranking = c.ranking.map((entry) => {
					const row = record(entry);

					if (typeof row.score !== 'number' || !Number.isFinite(row.score))
						throw new Error('Invalid candidate score.');

					return { id: text(row.id, 80), score: row.score, title: text(row.title) };
				});

				return {
					expected: ids(c.expected_required),
					name: text(c.case),
					ranking,
					relevance: text(c.relevance_check, 40),
					seconds:
						typeof c.seconds === 'number' && Number.isFinite(c.seconds) && c.seconds >= 0
							? c.seconds
							: null,
					selected: ids(c.selected),
					status: text(c.status, 40)
				};
			}),
			quality: text(data.quality_status, 40),
			status: text(data.status, 40)
		};
	}

	function clear() {
		revision++;
		report = null;
		error = '';
		fileName = '';
		busy = false;
		activeCase = 0;
	}

	onDestroy(() => {
		revision++;
	});

	async function loadReport(event: Event) {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		clear();
		const current = revision;

		busy = true;
		try {
			if (file.size > MAX_BYTES) throw new Error('Report exceeds 2 MiB.');

			const bytes = new Uint8Array(await file.arrayBuffer());
			const encoding =
				bytes[0] === 0xff && bytes[1] === 0xfe
					? 'utf-16le'
					: bytes[0] === 0xfe && bytes[1] === 0xff
						? 'utf-16be'
						: 'utf-8';
			const parsed = parseReport(
				JSON.parse(new TextDecoder(encoding, { fatal: true }).decode(bytes))
			);

			if (current !== revision) return;

			report = parsed;
			fileName = file.name;
		} catch (e) {
			if (current === revision) error = e instanceof Error ? e.message : 'Unable to read report.';
		} finally {
			if (current === revision) busy = false;
		}
	}
</script>

<details
	class="pointer-events-auto mx-auto mb-2 w-full max-w-3xl rounded-xl border border-border bg-background text-sm shadow-sm"
>
	<summary
		class="cursor-pointer select-none px-4 py-2.5 text-muted-foreground hover:text-foreground"
	>
		<span class="font-medium text-foreground">NYX Cognitive Diagnostics</span>

		<span class="ml-2 text-xs">Offline report viewer</span>
	</summary>

	<div class="max-h-[40dvh] overflow-auto border-t border-border px-4 py-3">
		<p class="mb-3 text-xs text-muted-foreground">
			Inspect saved Phase 1 evaluations. Reports remain in this browser tab; this panel does not
			route messages or change inference.
		</p>

		<div class="flex flex-wrap items-center gap-2">
			<label
				class="cursor-pointer rounded-md border border-border px-3 py-2 hover:bg-muted focus-within:ring-2 focus-within:ring-ring"
			>
				Open evaluation JSON
				<input accept=".json,application/json" class="sr-only" onchange={loadReport} type="file" />
			</label>

			<button
				class="rounded-md px-3 py-2 text-muted-foreground hover:bg-muted"
				onclick={clear}
				type="button">Clear</button
			>
		</div>

		{#if busy}<p class="mt-2 text-muted-foreground" role="status">Reading report...</p>{/if}

		{#if error}<p class="mt-2 text-destructive" role="alert">{error}</p>{/if}

		{#if report}
			<div class="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3">
				{#each [{ label: 'Relevance', value: passed + '/' + report.cases.length }, { label: 'Evaluation', value: report.status }, { label: 'Answer quality', value: report.quality }] as metric (metric.label)}
					<div class="min-w-0 rounded-lg bg-muted/50 p-3">
						<p class="text-xs text-muted-foreground">{metric.label}</p>

						<p class="break-words font-semibold">{metric.value}</p>
					</div>
				{/each}
			</div>

			<p class="mt-2 truncate text-xs text-muted-foreground" title={fileName}>{fileName}</p>

			<label class="mt-3 block text-xs text-muted-foreground" for="nyx-eval-case"
				>Evaluation case</label
			>

			<select
				bind:value={activeCase}
				class="mt-1 w-full rounded-md border border-border bg-background p-2"
				id="nyx-eval-case"
			>
				{#each report.cases as c, i (c.name)}<option value={i}>{c.name} - {c.relevance}</option
					>{/each}
			</select>

			{#if selectedCase}
				<div class="my-3 space-y-1 text-xs">
					<p><strong>State:</strong> {selectedCase.status}</p>

					<p><strong>Required:</strong> {selectedCase.expected.join(', ') || 'None'}</p>

					<p><strong>Selected:</strong> {selectedCase.selected.join(', ') || 'None'}</p>

					<p>
						<strong>Routing time:</strong>
						{selectedCase.seconds === null
							? 'Not measured'
							: Math.round(selectedCase.seconds * 1000) + ' ms'}
					</p>
				</div>

				<p class="mb-1 text-xs text-muted-foreground">
					Raw relevance scores - not calibrated probabilities
				</p>

				<div class="divide-y divide-border">
					{#each selectedCase.ranking as candidate (candidate.id)}
						<div class="flex items-start justify-between gap-3 py-2">
							<div class="min-w-0">
								<p class="break-words">{candidate.title}</p>

								<p class="text-xs text-muted-foreground">
									{candidate.id}{selectedCase.selected.includes(candidate.id) ? ' - selected' : ''}
								</p>
							</div>

							<span class="shrink-0 font-mono text-xs tabular-nums"
								>{candidate.score.toFixed(4)}</span
							>
						</div>
					{/each}
				</div>
			{/if}
		{/if}
	</div>
</details>
