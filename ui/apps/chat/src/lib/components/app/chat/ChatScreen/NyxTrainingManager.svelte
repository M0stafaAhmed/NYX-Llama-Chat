<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import {
		Database,
		Download,
		FileDown,
		FileJson,
		FlaskConical,
		Plus,
		Trash2
	} from '@lucide/svelte';
	import { NYX_MANIFEST_FILE_MAX_BYTES } from '#lib/constants/index.ts';
	import {
		NyxDatasetFormat,
		NyxTrainingJobStatus,
		NyxTrainingResourceStatus
	} from '#lib/enums/index.ts';
	import { nyxCognitiveStore, nyxTrainingStore } from '#lib/stores/index.ts';
	import type {
		NyxTrainingDataset,
		NyxTrainingHyperparameters,
		NyxTrainingJob
	} from '#lib/types/index.ts';
	import {
		createDefaultNyxTrainingHyperparameters,
		createNyxTrainingDatasetTemplate,
		parseNyxTrainingConfig,
		parseNyxTrainingHyperparameters
	} from '#lib/utils/nyx-training.ts';

	let baseCheckpointId = $state('');
	let datasetFormat = $state<NyxDatasetFormat>(NyxDatasetFormat.JSONL);
	let datasetName = $state('');
	let datasetPath = $state('');
	let datasetRecordCount = $state<number | undefined>(undefined);
	let error = $state('');
	let hyperparameters = $state<NyxTrainingHyperparameters>(
		createDefaultNyxTrainingHyperparameters()
	);
	let jobName = $state('');
	let manifestInput = $state<HTMLInputElement>();
	let notice = $state('');
	let outputPath = $state('');
	let selectedDatasetIds = $state<string[]>([]);

	function showError(cause: unknown, fallback: string): void {
		error = cause instanceof Error ? cause.message : fallback;
		notice = '';
	}

	function addDataset(): void {
    try {
        const timestamp = new Date().toISOString();

        const parsedRecordCount =
            datasetRecordCount == null
                ? null
                : Number(datasetRecordCount);

        const dataset: NyxTrainingDataset = {
            createdAt: timestamp,
            description: '',
            format: datasetFormat,
            id: crypto.randomUUID(),
            name: datasetName.trim(),
            path: datasetPath.trim(),
            recordCount: parsedRecordCount,
            status: NyxTrainingResourceStatus.CONFIGURED,
            updatedAt: timestamp
        };

        nyxTrainingStore.addDataset(dataset);

        datasetName = '';
        datasetPath = '';
        datasetRecordCount = undefined;

        notice = `Registered ${dataset.name}.`;
        error = '';
    } catch (cause) {
        console.error('Dataset registration failed:', cause);
        showError(cause, 'Unable to register training dataset.');
    }
}
	function addJob(): void {
		const timestamp = new Date().toISOString();
		const job: NyxTrainingJob = {
			baseCheckpointId: baseCheckpointId || null,
			createdAt: timestamp,
			datasetIds: [...selectedDatasetIds],
			finishedAt: null,
			hyperparameters: parseNyxTrainingHyperparameters($state.snapshot(hyperparameters)),
			id: crypto.randomUUID(),
			metrics: {},
			name: jobName,
			outputCheckpointId: null,
			outputPath,
			startedAt: null,
			status: NyxTrainingJobStatus.DRAFT,
			updatedAt: timestamp
		};

		try {
			nyxTrainingStore.addJob(job);
			jobName = '';
			baseCheckpointId = '';
			outputPath = '';
			selectedDatasetIds = [];
			hyperparameters = createDefaultNyxTrainingHyperparameters();
			notice = `Saved ${job.name} as a draft.`;
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to save training job.');
		}
	}

	function downloadConfiguration(): void {
		const content = JSON.stringify($state.snapshot(nyxTrainingStore.config), null, 2);
		const url = URL.createObjectURL(new Blob([content], { type: 'application/json' }));
		const link = document.createElement('a');

		link.download = 'nyx-training-laboratory.json';
		link.href = url;
		link.click();
		URL.revokeObjectURL(url);
	}

	function downloadDatasetTemplate(): void {
		const content = createNyxTrainingDatasetTemplate();
		const url = URL.createObjectURL(new Blob([content], { type: 'application/x-ndjson' }));
		const link = document.createElement('a');

		link.download = 'nyx-training-dataset-template.jsonl';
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
				throw new Error('Training manifests must be 512 KiB or smaller.');

			const config = parseNyxTrainingConfig(JSON.parse(await file.text()));

			nyxTrainingStore.replaceConfig(config);
			notice = `Imported ${config.datasets.length} datasets and ${config.jobs.length} jobs.`;
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to import training manifest.');
		}
	}

	function removeDataset(id: string): void {
		try {
			nyxTrainingStore.removeDataset(id);
			selectedDatasetIds = selectedDatasetIds.filter((datasetId) => datasetId !== id);
			notice = 'Dataset removed.';
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to remove dataset.');
		}
	}

	function toggleDataset(id: string): void {
		selectedDatasetIds = selectedDatasetIds.includes(id)
			? selectedDatasetIds.filter((datasetId) => datasetId !== id)
			: [...selectedDatasetIds, id];
	}

	function updateHyperparameter<K extends keyof NyxTrainingHyperparameters>(
		field: K,
		value: number
	): void {
		hyperparameters = { ...hyperparameters, [field]: value };
	}
</script>

<div class="space-y-5">
	<div class="grid gap-3 sm:grid-cols-4">
		{#each [{ label: 'Datasets', value: nyxTrainingStore.config.datasets.length.toString() }, { label: 'Draft jobs', value: nyxTrainingStore.config.jobs
						.filter(({ status }) => status === NyxTrainingJobStatus.DRAFT)
						.length.toString() }, { label: 'Completed jobs', value: nyxTrainingStore.config.jobs
					.filter(({ status }) => status === NyxTrainingJobStatus.COMPLETED)
					.length.toString() }, { label: 'Trainer', value: 'Not connected' }] as metric (metric.label)}
			<div class="rounded-xl border border-border bg-muted/30 p-4">
				<p class="text-xs text-muted-foreground">{metric.label}</p>

				<p class="mt-1 truncate font-semibold">{metric.value}</p>
			</div>
		{/each}
	</div>

	<div class="rounded-xl border border-amber-500/25 bg-amber-500/8 p-4 text-sm">
		<p class="font-medium text-amber-300">Dataset intake and job design are active</p>

		<p class="mt-1 text-muted-foreground">
			The repository has evaluation tooling but no supervised training API. This laboratory records
			datasets, hyperparameters and imported job evidence without pretending a browser-local draft
			is running. Dataset bytes stay outside localStorage and must be available to the future
			trainer by the registered path.
		</p>
	</div>

	<div class="grid gap-5 xl:grid-cols-2">
		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex items-start justify-between gap-3">
				<div>
					<h3 class="flex items-center gap-2 font-semibold">
						<Database class="size-icon-md" /> Training datasets
					</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Register the uploaded dataset path and evidence available to the trainer.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
					{nyxTrainingStore.config.datasets.length} registered
				</span>
			</div>

			<div class="mt-4 grid gap-2 sm:grid-cols-2">
				<Input bind:value={datasetName} placeholder="Dataset name" />

				<Input bind:value={datasetPath} placeholder="Local dataset path" />

				<select
					bind:value={datasetFormat}
					class="rounded-md border border-border bg-background px-3 py-2 text-sm"
				>
					<option value={NyxDatasetFormat.JSONL}>JSONL</option>

					<option value={NyxDatasetFormat.JSON}>JSON</option>

					<option value={NyxDatasetFormat.CSV}>CSV</option>

					<option value={NyxDatasetFormat.PARQUET}>Parquet</option>

					<option value={NyxDatasetFormat.DIRECTORY}>Directory</option>
				</select>

				<Input
					bind:value={datasetRecordCount}
					min="0"
					placeholder="Record count (optional)"
					type="number"
				/>
			</div>

			<div class="mt-3 flex flex-wrap gap-2">
				<Button onclick={addDataset} size="sm" variant="outline">
					<Plus class="size-icon-sm" /> Register dataset
				</Button>

				<Button onclick={downloadDatasetTemplate} size="sm" variant="ghost">
					<FileDown class="size-icon-sm" /> Download JSONL template
				</Button>
			</div>

			{#if notice}
				<p class="text-sm text-emerald-400" role="status">{notice}</p>
			{/if}

			{#if error}
				<p class="text-sm text-destructive" role="alert">{error}</p>
			{/if}

			<div class="mt-4 space-y-2">
				{#each nyxTrainingStore.config.datasets as dataset (dataset.id)}
					<div class="flex items-center gap-3 rounded-lg border border-border p-3">
						<input
							aria-label={`Use ${dataset.name} in the draft job`}
							checked={selectedDatasetIds.includes(dataset.id)}
							onchange={() => toggleDataset(dataset.id)}
							type="checkbox"
						/>

						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-medium">{dataset.name}</p>

							<p class="truncate text-xs text-muted-foreground">
								{dataset.format} - {dataset.path}
							</p>
						</div>

						<span class="text-xs text-amber-300">{dataset.status}</span>

						<Button
							aria-label={`Remove ${dataset.name}`}
							onclick={() => removeDataset(dataset.id)}
							size="icon-sm"
							variant="ghost"
						>
							<Trash2 class="size-icon-sm" />
						</Button>
					</div>
				{:else}
					<p
						class="rounded-lg border border-dashed border-border p-4 text-center text-sm text-muted-foreground"
					>
						No datasets registered. Upload the training dataset, then register its trainer-visible
						path.
					</p>
				{/each}
			</div>
		</section>

		<section class="rounded-xl border border-border bg-background/60 p-4">
			<h3 class="flex items-center gap-2 font-semibold">
				<FlaskConical class="size-icon-md" /> Draft training job
			</h3>

			<p class="mt-1 text-xs text-muted-foreground">
				Configure a supervised job. Saving a draft does not queue or execute it.
			</p>

			<div class="mt-4 grid gap-3 sm:grid-cols-2">
				<label class="text-xs font-medium text-muted-foreground">
					Job name
					<Input bind:value={jobName} class="mt-1" placeholder="Decision router fine-tune" />
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Base decision checkpoint
					<select
						bind:value={baseCheckpointId}
						class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
					>
						<option value="">No checkpoint selected</option>

						{#each nyxCognitiveStore.config.checkpoints as checkpoint (checkpoint.id)}
							<option value={checkpoint.id}>{checkpoint.name}</option>
						{/each}
					</select>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Learning rate
					<Input
						class="mt-1"
						min="0"
						oninput={(event) =>
							updateHyperparameter('learningRate', Number(event.currentTarget.value))}
						step="0.000001"
						type="number"
						value={hyperparameters.learningRate}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Epochs
					<Input
						class="mt-1"
						min="1"
						oninput={(event) => updateHyperparameter('epochs', Number(event.currentTarget.value))}
						type="number"
						value={hyperparameters.epochs}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Batch size
					<Input
						class="mt-1"
						min="1"
						oninput={(event) =>
							updateHyperparameter('batchSize', Number(event.currentTarget.value))}
						type="number"
						value={hyperparameters.batchSize}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Maximum steps (0 = automatic)
					<Input
						class="mt-1"
						min="0"
						oninput={(event) => updateHyperparameter('maxSteps', Number(event.currentTarget.value))}
						type="number"
						value={hyperparameters.maxSteps}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Validation split
					<Input
						class="mt-1"
						max="0.5"
						min="0"
						oninput={(event) =>
							updateHyperparameter('validationSplit', Number(event.currentTarget.value))}
						step="0.01"
						type="number"
						value={hyperparameters.validationSplit}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Warmup ratio
					<Input
						class="mt-1"
						max="1"
						min="0"
						oninput={(event) =>
							updateHyperparameter('warmupRatio', Number(event.currentTarget.value))}
						step="0.01"
						type="number"
						value={hyperparameters.warmupRatio}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Weight decay
					<Input
						class="mt-1"
						max="1"
						min="0"
						oninput={(event) =>
							updateHyperparameter('weightDecay', Number(event.currentTarget.value))}
						step="0.01"
						type="number"
						value={hyperparameters.weightDecay}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Seed
					<Input
						class="mt-1"
						min="0"
						oninput={(event) => updateHyperparameter('seed', Number(event.currentTarget.value))}
						type="number"
						value={hyperparameters.seed}
					/>
				</label>
			</div>

			<label class="mt-3 block text-xs font-medium text-muted-foreground">
				Output checkpoint path
				<Input
					bind:value={outputPath}
					class="mt-1"
					placeholder="D:\NYX\decision\checkpoints\run-name"
				/>
			</label>

			<p class="mt-3 text-xs text-muted-foreground">
				{selectedDatasetIds.length} dataset(s) selected from the registry.
			</p>

			<Button class="mt-3" onclick={addJob} size="sm">
				<Plus class="size-icon-sm" /> Save draft
			</Button>
		</section>
	</div>

	<section class="rounded-xl border border-border bg-background/60 p-4">
		<div class="flex items-start justify-between gap-3">
			<div>
				<h3 class="font-semibold">Training job history</h3>

				<p class="mt-1 text-xs text-muted-foreground">
					Drafts are local. Non-draft states and metrics must arrive through imported trainer
					evidence.
				</p>
			</div>

			<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
				{nyxTrainingStore.config.jobs.length} jobs
			</span>
		</div>

		<div class="mt-4 space-y-2">
			{#each nyxTrainingStore.config.jobs as job (job.id)}
				<div
					class={[
						'flex w-full items-center gap-3 rounded-lg border p-3',
						nyxTrainingStore.config.activeJobId === job.id
							? 'border-violet-500/50 bg-violet-500/5'
							: 'border-border'
					]}
				>
					<button
						class="flex min-w-0 flex-1 items-center gap-3 text-left"
						onclick={() => nyxTrainingStore.selectJob(job.id)}
						type="button"
					>
						<span class="min-w-0 flex-1">
							<span class="block truncate text-sm font-medium">{job.name}</span>

							<span class="block truncate text-xs text-muted-foreground">
								{job.datasetIds.length} dataset(s) - {job.outputPath || 'No output path'}
							</span>
						</span>

						<span class="text-xs text-amber-300">{job.status}</span>
					</button>

					<Button
						aria-label={`Remove ${job.name}`}
						onclick={() => nyxTrainingStore.removeJob(job.id)}
						size="icon-sm"
						variant="ghost"
					>
						<Trash2 class="size-icon-sm" />
					</Button>
				</div>
			{:else}
				<p
					class="rounded-lg border border-dashed border-border p-4 text-center text-sm text-muted-foreground"
				>
					No training jobs recorded.
				</p>
			{/each}
		</div>

		{#if nyxTrainingStore.activeJob}
			<div class="mt-4 grid gap-3 rounded-lg bg-muted/30 p-4 text-sm sm:grid-cols-3">
				<div>
					<p class="text-xs text-muted-foreground">Lifecycle evidence</p>

					<p class="font-medium">
						{nyxTrainingStore.activeJob.startedAt ? 'Started' : 'Never started'}
						/
						{nyxTrainingStore.activeJob.finishedAt ? 'finished' : 'not finished'}
					</p>
				</div>

				<div>
					<p class="text-xs text-muted-foreground">Output checkpoint</p>

					<p class="truncate font-medium">
						{nyxTrainingStore.activeJob.outputCheckpointId ?? 'Not produced'}
					</p>
				</div>

				<div>
					<p class="text-xs text-muted-foreground">Recorded metrics</p>

					<p class="font-medium">
						{Object.keys(nyxTrainingStore.activeJob.metrics).length || 'None'}
					</p>
				</div>
			</div>
		{/if}
	</section>

	<div
		class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border p-4"
	>
		<div>
			<p class="font-medium">Portable Phase 4 manifest</p>

			<p class="text-xs text-muted-foreground">
				Export dataset references, job designs and imported evidence without dataset bytes or model
				weights.
			</p>
		</div>

		<div class="flex gap-2">
			<Button onclick={downloadConfiguration} size="sm" variant="outline">
				<Download class="size-icon-sm" /> Export
			</Button>

			<Button onclick={() => manifestInput?.click()} size="sm" variant="outline">
				<FileJson class="size-icon-sm" /> Import
			</Button>
		</div>
	</div>

	<input
		bind:this={manifestInput}
		accept="application/json,.json"
		class="hidden"
		onchange={importConfiguration}
		type="file"
	/>
</div>
