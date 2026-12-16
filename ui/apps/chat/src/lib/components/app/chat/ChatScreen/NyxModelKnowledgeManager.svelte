<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Database, Download, FileJson, FolderPlus, HardDrive, Trash2 } from '@lucide/svelte';
	import { NYX_MANIFEST_FILE_MAX_BYTES } from '#lib/constants/index.ts';
	import { nyxModelKnowledgeStore } from '#lib/stores/index.ts';
	import type { NyxCheckpoint, NyxKnowledgeSource } from '#lib/types/index.ts';
	import { parseNyxModelKnowledgeConfig } from '#lib/utils/nyx-model-knowledge.ts';

	let checkpointName = $state('');
	let checkpointPath = $state('');
	let checkpointArchitecture = $state('');
	let checkpointQuantization = $state('');
	let sourceName = $state('');
	let sourcePath = $state('');
	let sourceKind = $state<NyxKnowledgeSource['kind']>('file');
	let notice = $state('');
	let error = $state('');
	let manifestInput = $state<HTMLInputElement>();

	function addCheckpoint(): void {
		const timestamp = new Date().toISOString();
		const checkpoint: NyxCheckpoint = {
			architecture: checkpointArchitecture,
			createdAt: timestamp,
			description: '',
			id: crypto.randomUUID(),
			metrics: {},
			name: checkpointName,
			path: checkpointPath,
			quantization: checkpointQuantization,
			status: 'unverified',
			updatedAt: timestamp
		};

		try {
			nyxModelKnowledgeStore.addCheckpoint(checkpoint);
			checkpointName = '';
			checkpointPath = '';
			checkpointArchitecture = '';
			checkpointQuantization = '';
			notice = `Registered ${checkpoint.name}.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to register checkpoint.';
		}
	}

	function addKnowledgeSource(): void {
		const timestamp = new Date().toISOString();
		const source: NyxKnowledgeSource = {
			createdAt: timestamp,
			description: '',
			enabled: true,
			id: crypto.randomUUID(),
			kind: sourceKind,
			name: sourceName,
			path: sourcePath,
			status: 'unverified',
			updatedAt: timestamp
		};

		try {
			nyxModelKnowledgeStore.addKnowledgeSource(source);
			sourceName = '';
			sourcePath = '';
			notice = `Registered ${source.name}.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to register knowledge source.';
		}
	}

	function downloadConfiguration(): void {
		const content = JSON.stringify($state.snapshot(nyxModelKnowledgeStore.config), null, 2);
		const url = URL.createObjectURL(new Blob([content], { type: 'application/json' }));
		const link = document.createElement('a');

		link.download = 'nyx-model-knowledge.json';
		link.href = url;
		link.click();
		URL.revokeObjectURL(url);
	}

	async function importConfiguration(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		try {
			if (file.size > NYX_MANIFEST_FILE_MAX_BYTES)
				throw new Error('Model and knowledge manifests must be 512 KiB or smaller.');

			const config = parseNyxModelKnowledgeConfig(JSON.parse(await file.text()));

			nyxModelKnowledgeStore.replaceConfig(config);
			notice = `Imported ${config.checkpoints.length} checkpoints and ${config.knowledgeSources.length} knowledge sources.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to import the manifest.';
		}
	}
</script>

<div class="space-y-5">
	<div class="rounded-xl border border-amber-500/25 bg-amber-500/8 p-4 text-sm">
		<p class="font-medium text-amber-300">Catalog and launch intent</p>

		<p class="mt-1 text-muted-foreground">
			This phase records selectable checkpoints and knowledge paths. Entries remain unverified until
			the local runtime service validates and loads them; the browser does not pretend to inspect
			your filesystem.
		</p>
	</div>

	<div class="grid gap-5 xl:grid-cols-2">
		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex items-start justify-between gap-3">
				<div>
					<h3 class="flex items-center gap-2 font-semibold">
						<HardDrive class="size-icon-md" /> Checkpoints
					</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Choose the checkpoint intended for future runtime launch.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
					{nyxModelKnowledgeStore.config.checkpoints.length} registered
				</span>
			</div>

			<div class="mt-4 grid gap-2 sm:grid-cols-2">
				<Input bind:value={checkpointName} placeholder="Checkpoint name" />

				<Input bind:value={checkpointPath} placeholder="Local path to model or checkpoint" />

				<Input bind:value={checkpointArchitecture} placeholder="Architecture (optional)" />

				<Input bind:value={checkpointQuantization} placeholder="Quantization (optional)" />
			</div>

			<Button class="mt-3" onclick={addCheckpoint} size="sm" variant="outline">
				<Database class="size-icon-sm" /> Register checkpoint
			</Button>

			<div class="mt-4 space-y-2">
				{#each nyxModelKnowledgeStore.config.checkpoints as checkpoint (checkpoint.id)}
					<div class="flex items-center gap-3 rounded-lg border border-border p-3">
						<input
							aria-label={`Select ${checkpoint.name}`}
							checked={nyxModelKnowledgeStore.config.activeCheckpointId === checkpoint.id}
							onchange={() => nyxModelKnowledgeStore.selectCheckpoint(checkpoint.id)}
							type="radio"
						/>

						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-medium">{checkpoint.name}</p>

							<p class="truncate text-xs text-muted-foreground">{checkpoint.path}</p>
						</div>

						<span class="text-xs text-amber-300">{checkpoint.status}</span>

						<Button
							aria-label={`Remove ${checkpoint.name}`}
							onclick={() => nyxModelKnowledgeStore.removeCheckpoint(checkpoint.id)}
							size="icon-sm"
							variant="ghost"><Trash2 class="size-icon-sm" /></Button
						>
					</div>
				{:else}
					<p
						class="rounded-lg border border-dashed border-border p-4 text-center text-sm text-muted-foreground"
					>
						No checkpoints registered.
					</p>
				{/each}
			</div>
		</section>

		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex items-start justify-between gap-3">
				<div>
					<h3 class="flex items-center gap-2 font-semibold">
						<FolderPlus class="size-icon-md" /> Knowledge sources
					</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Build the source set that a later retrieval service will index.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
					{nyxModelKnowledgeStore.config.knowledgeSources.filter(({ enabled }) => enabled).length} enabled
				</span>
			</div>

			<div class="mt-4 grid gap-2 sm:grid-cols-[1fr_1fr_auto]">
				<Input bind:value={sourceName} placeholder="Source name" />

				<Input bind:value={sourcePath} placeholder="Local path or manifest path" />

				<select
					bind:value={sourceKind}
					class="rounded-md border border-border bg-background px-3 py-2 text-sm"
				>
					<option value="file">File</option>

					<option value="directory">Directory</option>

					<option value="manifest">Manifest</option>
				</select>
			</div>

			<Button class="mt-3" onclick={addKnowledgeSource} size="sm" variant="outline">
				<FolderPlus class="size-icon-sm" /> Register source
			</Button>

			<div class="mt-4 space-y-2">
				{#each nyxModelKnowledgeStore.config.knowledgeSources as source (source.id)}
					<div class="flex items-center gap-3 rounded-lg border border-border p-3">
						<input
							aria-label={`Enable ${source.name}`}
							checked={source.enabled}
							onchange={() => nyxModelKnowledgeStore.toggleKnowledgeSource(source.id)}
							type="checkbox"
						/>

						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-medium">{source.name}</p>

							<p class="truncate text-xs text-muted-foreground">{source.kind} - {source.path}</p>
						</div>

						<span class="text-xs text-amber-300">{source.status}</span>

						<Button
							aria-label={`Remove ${source.name}`}
							onclick={() => nyxModelKnowledgeStore.removeKnowledgeSource(source.id)}
							size="icon-sm"
							variant="ghost"><Trash2 class="size-icon-sm" /></Button
						>
					</div>
				{:else}
					<p
						class="rounded-lg border border-dashed border-border p-4 text-center text-sm text-muted-foreground"
					>
						No knowledge sources registered.
					</p>
				{/each}
			</div>
		</section>
	</div>

	<div
		class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border p-4"
	>
		<div>
			<p class="font-medium">Portable Phase 2 manifest</p>

			<p class="text-xs text-muted-foreground">
				Export or restore the catalog without embedding model weights or knowledge files.
			</p>
		</div>

		<div class="flex gap-2">
			<Button onclick={downloadConfiguration} size="sm" variant="outline"
				><Download class="size-icon-sm" /> Export</Button
			>

			<Button onclick={() => manifestInput?.click()} size="sm" variant="outline"
				><FileJson class="size-icon-sm" /> Import</Button
			>
		</div>
	</div>

	{#if notice}<p class="text-sm text-emerald-400" role="status">{notice}</p>{/if}

	{#if error}<p class="text-sm text-destructive" role="alert">{error}</p>{/if}

	<input
		bind:this={manifestInput}
		accept="application/json,.json"
		class="hidden"
		onchange={importConfiguration}
		type="file"
	/>
</div>
