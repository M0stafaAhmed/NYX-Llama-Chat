<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import {
		Database,
		Download,
		FileDown,
		FileJson,
		FlaskConical,
		Play,
		Plus,
		Square,
		Trash2
	} from '@lucide/svelte';
	import { NYX_MANIFEST_FILE_MAX_BYTES } from '#lib/constants/index.ts';
	import {
		NyxDatasetFormat,
		NyxTrainingJobStatus,
		NyxTrainingResourceStatus
	} from '#lib/enums/index.ts';
	import {
		cancelNyxTraining,
		getNyxTrainingStatus,
		previewNyxTraining,
		startNyxTraining
	} from '#lib/services/nyx-training.service.ts';
	import { nyxCognitiveStore, nyxTrainingStore } from '#lib/stores/index.ts';
	import type {
		NyxTrainingDataset,
		NyxTrainingHyperparameters,
		NyxTrainingJob,
		NyxTrainingRuntimeState
	} from '#lib/types/index.ts';
	import {
		createDefaultNyxTrainingHyperparameters,
		createNyxTrainingDatasetTemplate,
		parseNyxTrainingConfig,
		parseNyxTrainingHyperparameters
	} from '#lib/utils/nyx-training.ts';
	import { onMount } from 'svelte';

	let baseCheckpointId = $state('');
	let datasetFormat = $state<NyxDatasetFormat>(NyxDatasetFormat.DIRECTORY);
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
	let previewBusy = $state(false);
	let previewLine = $state('');
	let selectedDatasetIds = $state<string[]>([]);
	let runtime = $state<NyxTrainingRuntimeState | null>(null);
	let runtimeBusy = $state(false);

	function showError(cause: unknown, fallback: string): void {
		error = cause instanceof Error ? cause.message : fallback;
		notice = '';
	}

	function addDataset(): void {
		try {
			const timestamp = new Date().toISOString();
			const parsedRecordCount = datasetRecordCount == null ? null : Number(datasetRecordCount);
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
	function createJob(): NyxTrainingJob {
		const timestamp = new Date().toISOString();

		return {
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
	}

	let editingId = $state<string | null>(null);
	let missingCheckpoint = $derived(
		baseCheckpointId && !nyxCognitiveStore.config.checkpoints.some((item) => item.id === baseCheckpointId && item.status !== 'missing')
	);
	let missingDatasets = $derived(selectedDatasetIds.filter((id) =>
		!nyxTrainingStore.config.datasets.some((item) => item.id === id && item.status !== NyxTrainingResourceStatus.MISSING)
	));

	function formKey(): string {
		return JSON.stringify([jobName, baseCheckpointId, outputPath, selectedDatasetIds, hyperparameters]);
	}

	let savedForm = $state(formKey());
	let previewVersion = 0;

	function clearPreview(): void {
		previewVersion++;
		previewBusy = false;
		previewLine = '';
	}

	$effect(() => {
		formKey();
		clearPreview();
	});

	function canReplaceForm(): boolean {
		return savedForm === formKey() || window.confirm('Discard unsaved changes to this draft?');
	}

	function resetJobForm(job?: NyxTrainingJob): void {
		clearPreview();
		editingId = job?.id ?? null;
		jobName = job?.name ?? '';
		baseCheckpointId = job?.baseCheckpointId ?? '';
		outputPath = job?.outputPath ?? '';
		selectedDatasetIds = [...(job?.datasetIds ?? [])];
		hyperparameters = job ? { ...job.hyperparameters } : createDefaultNyxTrainingHyperparameters();
		savedForm = formKey();
		error = '';
		notice = '';
	}

	function reopen(job: NyxTrainingJob): void {
		if (job.status !== NyxTrainingJobStatus.DRAFT || !canReplaceForm()) return;
		resetJobForm(job);
		notice = 'Reopened ' + job.name + ' for editing.';
	}

	function saveDraft(update: boolean): void {
		try {
			if (missingDatasets.length) throw new Error('Resolve missing datasets first.');
			if (missingCheckpoint) throw new Error('Resolve the missing checkpoint first.');
			const saved = nyxTrainingStore.saveDraft(createJob(), update ? editingId : null);
			resetJobForm(saved);
			notice = (update ? 'Updated ' : 'Saved ') + saved.name + ' as a draft.';
		} catch (cause) {
			notice = '';
			error = 'Unable to save draft. ' + (cause instanceof Error ? cause.message : 'Check browser storage.');
		}
	}

	function applyRuntime(value: NyxTrainingRuntimeState): void {
		runtime = value;

		if (!value.jobId) return;

		const status =
			value.status === 'running' || value.status === 'cancelling'
				? NyxTrainingJobStatus.RUNNING
				: value.status === 'completed'
					? NyxTrainingJobStatus.COMPLETED
					: value.status === 'failed'
						? NyxTrainingJobStatus.FAILED
						: value.status === 'cancelled'
							? NyxTrainingJobStatus.CANCELLED
							: null;

		if (!status) return;

		const checkpointName = value.checkpoint?.split(/[\\/]/).filter(Boolean).at(-1) ?? null;
		const metrics: Record<string, number> = { elapsedSeconds: value.elapsedSeconds };

		if (typeof value.progress.loss === 'number') metrics.loss = value.progress.loss;

		metrics.step = value.progress.step;

		nyxTrainingStore.updateJob(value.jobId, {
			finishedAt: value.finishedAt,
			metrics,
			outputCheckpointId: checkpointName,
			outputPath:
				value.checkpoint ??
				nyxTrainingStore.config.jobs.find(({ id }) => id === value.jobId)?.outputPath ??
				'',
			startedAt: value.startedAt,
			status,
			updatedAt: new Date().toISOString()
		});
	}

	async function startTraining(): Promise<void> {
		const submittedForm = formKey();
		const job = createJob();
		const checkpoint = nyxCognitiveStore.config.checkpoints.find(
			({ id }) => id === job.baseCheckpointId
		);
		const datasets = selectedDatasetIds.map((id) =>
			nyxTrainingStore.config.datasets.find((dataset) => dataset.id === id)
		);

		try {
			if (missingCheckpoint || missingDatasets.length) throw new Error('Resolve missing references first.');
			if (!checkpoint) throw new Error('Select a base decision checkpoint.');

			if (!job.outputPath) throw new Error('Choose an output checkpoint directory.');

			if (datasets.some((dataset) => !dataset))
				throw new Error('A selected dataset no longer exists.');
			if (
				datasets.some(
					(dataset) =>
						dataset?.format !== NyxDatasetFormat.DIRECTORY &&
						dataset?.format !== NyxDatasetFormat.JSONL
				)
			)
				throw new Error('The decision trainer accepts dataset bundle directories or NYX JSONL files.');

			nyxTrainingStore.addJob(job);
			runtimeBusy = true;
			applyRuntime(
				await startNyxTraining({
					baseCheckpointPath: checkpoint.path,
					datasetPaths: datasets.map((dataset) => {
						const value = dataset!;
						if (
							value.format === NyxDatasetFormat.JSONL &&
							!value.path.toLowerCase().endsWith('.jsonl') &&
							value.name.toLowerCase().endsWith('.jsonl')
						) {
							const separator = value.path.includes('\\') ? '\\' : '/';
							return `${value.path.replace(/[\\/]+$/, '')}${separator}${value.name}`;
						}
						return value.path;
					}),
					hyperparameters: job.hyperparameters,
					jobId: job.id,
					outputDirectory: job.outputPath
				})
			);
			if (submittedForm === formKey()) resetJobForm();
			notice = `Started ${job.name}.`;
			error = '';
		} catch (cause) {
			if (nyxTrainingStore.config.jobs.some(({ id }) => id === job.id))
				nyxTrainingStore.updateJob(job.id, {
					finishedAt: new Date().toISOString(),
					status: NyxTrainingJobStatus.FAILED,
					updatedAt: new Date().toISOString()
				});

			showError(cause, 'Unable to start training.');
		} finally {
			runtimeBusy = false;
		}
	}

	async function previewSplit(): Promise<void> {
		const version = ++previewVersion;
		const job = createJob();
		const checkpoint = nyxCognitiveStore.config.checkpoints.find(
			({ id }) => id === job.baseCheckpointId
		);
		const datasets = selectedDatasetIds.map((id) =>
			nyxTrainingStore.config.datasets.find((dataset) => dataset.id === id)
		);

		try {
			if (missingCheckpoint || missingDatasets.length) throw new Error('Resolve missing references first.');
			if (!checkpoint) throw new Error('Select a base decision checkpoint.');
			if (datasets.some((dataset) => !dataset))
				throw new Error('A selected dataset no longer exists.');

			previewBusy = true;
			const preview = await previewNyxTraining({
				baseCheckpointPath: checkpoint.path,
				datasetPaths: datasets.map((dataset) => dataset!.path),
				hyperparameters: job.hyperparameters,
				jobId: job.id,
				outputDirectory: job.outputPath || checkpoint.path
			});

			if (version !== previewVersion) return;
			if (!preview.ok || !preview.dataset) throw new Error(preview.error ?? 'Unable to read the split.');

			const evaluation = preview.dataset.evaluation;
			const parts = evaluation.partitions ?? {};
			const names = Object.keys(parts).filter((name) => parts[name].status === 'evaluated');
			const tasks = names.reduce((total, name) => total + parts[name].tasks, 0);
			const ratio = Math.round(job.hyperparameters.validationSplit * 100);

			previewLine =
				evaluation.status === 'not_evaluated'
					? 'Holdout: none - no evaluation partition; training would not be evaluated.'
					: `Holdout: ${ratio > 0 ? `${ratio}% - ` : ''}${names.length} partition(s) / ${tasks} record(s)`;
			error = '';
		} catch (cause) {
			if (version !== previewVersion) return;
			previewLine = '';
			showError(cause, 'Unable to preview the evaluation split.');
		} finally {
			if (version === previewVersion) previewBusy = false;
		}
	}

	async function cancelTraining(): Promise<void> {
		try {
			runtimeBusy = true;
			applyRuntime(await cancelNyxTraining());
		} catch (cause) {
			showError(cause, 'Unable to cancel training.');
		} finally {
			runtimeBusy = false;
		}
	}

	onMount(() => {
		let stopped = false;

		const poll = async () => {
			try {
				const value = await getNyxTrainingStatus();

				if (!stopped) applyRuntime(value);
			} catch {
				// The static build can run without the local NYX process bridge.
			}
		};

		void poll();
		const interval = window.setInterval(poll, 1000);

		return () => {
			stopped = true;
			window.clearInterval(interval);
		};
	});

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

			const config = parseNyxTrainingConfig(JSON.parse(await file.text()), true);

			if (!canReplaceForm()) return;
			nyxTrainingStore.replaceConfig(config);
			resetJobForm();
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
					.length.toString() }, { label: 'Trainer', value: runtime?.status ?? 'Unavailable' }] as metric (metric.label)}
			<div class="rounded-xl border border-border bg-muted/30 p-4">
				<p class="text-xs text-muted-foreground">{metric.label}</p>

				<p class="mt-1 truncate font-semibold">{metric.value}</p>
			</div>
		{/each}
	</div>

	<div class="rounded-xl border border-violet-500/25 bg-violet-500/8 p-4 text-sm">
		<p class="font-medium text-violet-300">Local decision-model trainer</p>

		<p class="mt-1 text-muted-foreground">
			Start Training runs the supervised trainer through this local server. It accepts either NYX
			JSONL files generated from the downloadable template or validated dataset bundle directories.
			The trainer creates a new timestamped checkpoint and never writes into the selected base checkpoint.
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
						Register NYX template JSONL files or existing decision-training bundle directories.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
					{nyxTrainingStore.config.datasets.length} registered
				</span>
			</div>

			<div class="mt-4 grid gap-2 sm:grid-cols-2">
				<Input bind:value={datasetName} placeholder="Dataset name" />

				<Input bind:value={datasetPath} placeholder="JSONL file or dataset bundle path" />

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
						{#if missingCheckpoint && !nyxCognitiveStore.config.checkpoints.some((item) => item.id === baseCheckpointId)}
							<option value={baseCheckpointId}>Missing checkpoint: {baseCheckpointId}</option>
						{/if}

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
					Holdout ratio (JSONL; 0 = bundle-defined)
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
				<label class="text-xs font-medium text-muted-foreground">
					Split seed
					<Input
						class="mt-1"
						min="0"
						oninput={(event) => updateHyperparameter('splitSeed', Number(event.currentTarget.value))}
						type="number"
						value={hyperparameters.splitSeed}
					/>
				</label>
				<label class="text-xs font-medium text-muted-foreground">
					<input type="checkbox" bind:checked={hyperparameters.allowGeneratedSplit} />
					Allow generated split
				</label>
			</div>

			<label class="mt-3 block text-xs font-medium text-muted-foreground">
				Output checkpoint directory
				<Input
					bind:value={outputPath}
					class="mt-1"
					placeholder="D:\NYX\decision\checkpoints\run-name"
				/>
			</label>

			<p class="mt-3 text-xs text-muted-foreground">
				{selectedDatasetIds.length} dataset(s) selected from the registry.
			</p>

			{#if missingCheckpoint}
				<p role="alert">Missing checkpoint {baseCheckpointId}. Choose another or clear the selection.</p>
			{/if}
			{#each missingDatasets as id}
				<p role="alert">Missing dataset {id}. Select a replacement in the registry.
					<Button size="sm" variant="outline" onclick={() => toggleDataset(id)}>Remove reference</Button>
				</p>
			{/each}

			{#if previewLine}
				<p class="mt-1 text-xs text-muted-foreground">{previewLine}</p>
			{/if}

			<div class="mt-3 flex flex-wrap gap-2">
				{#if editingId}
					<Button onclick={() => saveDraft(true)} size="sm">Update draft</Button>
					<Button onclick={() => saveDraft(false)} size="sm" variant="outline">Save as copy</Button>
					<Button onclick={() => { if (canReplaceForm()) resetJobForm(); }} size="sm" variant="ghost">
						New draft
					</Button>
				{:else}
					<Button onclick={() => saveDraft(false)} size="sm" variant="outline">
						<Plus class="size-icon-sm" /> Save draft
					</Button>
				{/if}

				<Button disabled={previewBusy || runtimeBusy} onclick={previewSplit} size="sm" variant="outline">
					<FlaskConical class="size-icon-sm" /> Preview holdout
				</Button>

				<Button
					disabled={runtimeBusy || runtime?.status === 'running'}
					onclick={startTraining}
					size="sm"
				>
					<Play class="size-icon-sm" /> Start training
				</Button>

				{#if runtime?.status === 'running' || runtime?.status === 'cancelling'}
					<Button disabled={runtimeBusy} onclick={cancelTraining} size="sm" variant="destructive">
						<Square class="size-icon-sm" /> Stop
					</Button>
				{/if}
			</div>

			{#if runtime}
				<div class="mt-4 rounded-lg border border-border bg-black/20 p-3 text-xs">
					<div class="grid gap-2 sm:grid-cols-4">
						<p><span class="text-muted-foreground">State</span><br />{runtime.status}</p>

						<p>
							<span class="text-muted-foreground">Epoch</span><br />{runtime.progress
								.epoch}/{runtime.progress.epochs}
						</p>

						<p>
							<span class="text-muted-foreground">Step</span><br />{runtime.progress.step}/{runtime
								.progress.steps || '?'}
						</p>

						<p>
							<span class="text-muted-foreground">Loss</span><br />{runtime.progress.loss?.toFixed(
								6
							) ?? '-'}
						</p>

						<p>
							<span class="text-muted-foreground">Elapsed</span><br
							/>{runtime.elapsedSeconds.toFixed(1)} s
						</p>

						<p>
							<span class="text-muted-foreground">VRAM free</span><br />{typeof runtime.telemetry
								.vramFreeMiB === 'number'
								? `${runtime.telemetry.vramFreeMiB.toFixed(0)} MiB`
								: '-'}
						</p>

						<p class="sm:col-span-2">
							<span class="text-muted-foreground">Checkpoint</span><br /><span class="break-all"
								>{runtime.checkpoint ?? '-'}</span
							>
						</p>
					</div>

					{#if runtime.error}<p class="mt-2 text-red-300">{runtime.error}</p>{/if}

					<pre
						class="mt-3 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-black/40 p-2">{runtime.logs
							.slice(-80)
							.map(({ line }) => line)
							.join('\n') || 'Waiting for trainer output...'}</pre>
				</div>
			{/if}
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

					{#if job.status === NyxTrainingJobStatus.DRAFT}
						<Button aria-label={'Reopen ' + job.name} disabled={runtimeBusy}
							onclick={() => reopen(job)} size="sm" variant="outline">Reopen</Button>
					{/if}
					<Button
						disabled={editingId === job.id}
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
