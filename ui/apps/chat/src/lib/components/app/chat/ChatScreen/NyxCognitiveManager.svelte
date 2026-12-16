<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import {
		ArrowDown,
		ArrowUp,
		BrainCircuit,
		Download,
		FileJson,
		GitBranch,
		Plus,
		Trash2
	} from '@lucide/svelte';
	import { NYX_MANIFEST_FILE_MAX_BYTES } from '#lib/constants/index.ts';
	import {
		NyxCognitiveMethodStatus,
		NyxDecisionCheckpointStatus,
		NyxTieBreak
	} from '#lib/enums/index.ts';
	import { nyxCognitiveStore } from '#lib/stores/index.ts';
	import type {
		NyxCognitiveMethod,
		NyxDecisionCheckpoint,
		NyxRoutingConfig
	} from '#lib/types/index.ts';
	import { parseNyxCognitiveConfig } from '#lib/utils/nyx-cognitive.ts';

	let checkpointArchitecture = $state('');
	let checkpointName = $state('');
	let checkpointPath = $state('');
	let checkpointVersion = $state('');
	let error = $state('');
	let manifestInput = $state<HTMLInputElement>();
	let methodId = $state('');
	let methodName = $state('');
	let notice = $state('');

	function showError(cause: unknown, fallback: string): void {
		error = cause instanceof Error ? cause.message : fallback;
		notice = '';
	}

	function addCheckpoint(): void {
		const timestamp = new Date().toISOString();
		const checkpoint: NyxDecisionCheckpoint = {
			architecture: checkpointArchitecture,
			createdAt: timestamp,
			description: '',
			id: crypto.randomUUID(),
			metrics: {},
			name: checkpointName,
			path: checkpointPath,
			status: NyxDecisionCheckpointStatus.CONFIGURED,
			updatedAt: timestamp,
			version: checkpointVersion
		};

		try {
			nyxCognitiveStore.addCheckpoint(checkpoint);
			checkpointArchitecture = '';
			checkpointName = '';
			checkpointPath = '';
			checkpointVersion = '';
			notice = `Registered ${checkpoint.name}.`;
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to register decision checkpoint.');
		}
	}

	function addMethod(): void {
		const method: NyxCognitiveMethod = {
			enabled: true,
			id: methodId,
			name: methodName,
			priority: nyxCognitiveStore.config.methods.length,
			status: NyxCognitiveMethodStatus.CONFIGURED,
			threshold: null
		};

		try {
			nyxCognitiveStore.addMethod(method);
			methodId = '';
			methodName = '';
			notice = `Registered ${method.name}.`;
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to register cognitive method.');
		}
	}

	function downloadConfiguration(): void {
		const content = JSON.stringify($state.snapshot(nyxCognitiveStore.config), null, 2);
		const url = URL.createObjectURL(new Blob([content], { type: 'application/json' }));
		const link = document.createElement('a');

		link.download = 'nyx-cognitive-engine.json';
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
				throw new Error('Cognitive manifests must be 512 KiB or smaller.');

			const config = parseNyxCognitiveConfig(JSON.parse(await file.text()));

			nyxCognitiveStore.replaceConfig(config);
			notice = `Imported ${config.checkpoints.length} decision checkpoints and ${config.methods.length} methods.`;
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to import cognitive manifest.');
		}
	}

	function updateRouting<K extends keyof NyxRoutingConfig>(
		field: K,
		value: NyxRoutingConfig[K]
	): void {
		try {
			nyxCognitiveStore.setRouting({
				...$state.snapshot(nyxCognitiveStore.config.routing),
				[field]: value
			});
			notice = 'Routing configuration saved.';
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to update routing configuration.');
		}
	}

	function updateMethodThreshold(id: string, raw: string): void {
		try {
			nyxCognitiveStore.updateMethodThreshold(id, raw.trim() ? Number(raw) : null);
			notice = 'Method threshold saved.';
			error = '';
		} catch (cause) {
			showError(cause, 'Unable to update method threshold.');
		}
	}
</script>

<div class="space-y-5">
	<div class="grid gap-3 sm:grid-cols-4">
		{#each [{ label: 'Checkpoint', value: nyxCognitiveStore.activeCheckpoint?.name ?? 'None' }, { label: 'Checkpoint state', value: nyxCognitiveStore.activeCheckpoint?.status ?? 'Not configured' }, { label: 'Runtime', value: 'Not connected' }, { label: 'Enabled methods', value: nyxCognitiveStore.config.methods
						.filter(({ enabled }) => enabled)
						.length.toString() }] as metric (metric.label)}
			<div class="rounded-xl border border-border bg-muted/30 p-4">
				<p class="text-xs text-muted-foreground">{metric.label}</p>

				<p class="mt-1 truncate font-semibold" title={metric.value}>{metric.value}</p>
			</div>
		{/each}
	</div>

	<div class="rounded-xl border border-amber-500/25 bg-amber-500/8 p-4 text-sm">
		<p class="font-medium text-amber-300">Configuration is not runtime state</p>

		<p class="mt-1 text-muted-foreground">
			The server exposes a decision-model API, but this browser cannot load a checkpoint from an
			arbitrary local path. Phase 3 records and validates routing intent; runtime loading remains
			disconnected until a supervised local service is added.
		</p>
	</div>

	<div class="grid gap-5 xl:grid-cols-2">
		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex items-start justify-between gap-3">
				<div>
					<h3 class="flex items-center gap-2 font-semibold">
						<BrainCircuit class="size-icon-md" /> Decision checkpoints
					</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Separate router checkpoints from the primary language model catalog.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">
					{nyxCognitiveStore.config.checkpoints.length} registered
				</span>
			</div>

			<div class="mt-4 grid gap-2 sm:grid-cols-2">
				<Input bind:value={checkpointName} placeholder="Checkpoint name" />

				<Input bind:value={checkpointPath} placeholder="Local checkpoint path" />

				<Input bind:value={checkpointArchitecture} placeholder="Architecture (optional)" />

				<Input bind:value={checkpointVersion} placeholder="Version (optional)" />
			</div>

			<Button class="mt-3" onclick={addCheckpoint} size="sm" variant="outline">
				<Plus class="size-icon-sm" /> Register checkpoint
			</Button>

			<div class="mt-4 space-y-2">
				{#each nyxCognitiveStore.config.checkpoints as checkpoint (checkpoint.id)}
					<div class="flex items-center gap-3 rounded-lg border border-border p-3">
						<input
							aria-label={`Select ${checkpoint.name}`}
							checked={nyxCognitiveStore.config.activeCheckpointId === checkpoint.id}
							onchange={() => nyxCognitiveStore.selectCheckpoint(checkpoint.id)}
							type="radio"
						/>

						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-medium">{checkpoint.name}</p>

							<p class="truncate text-xs text-muted-foreground">
								{checkpoint.version || 'Unversioned'} - {checkpoint.path}
							</p>
						</div>

						<span class="text-xs text-amber-300">{checkpoint.status}</span>

						<Button
							aria-label={`Remove ${checkpoint.name}`}
							onclick={() => nyxCognitiveStore.removeCheckpoint(checkpoint.id)}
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
						No decision checkpoints registered.
					</p>
				{/each}
			</div>
		</section>

		<section class="rounded-xl border border-border bg-background/60 p-4">
			<h3 class="flex items-center gap-2 font-semibold">
				<GitBranch class="size-icon-md" /> Routing configuration
			</h3>

			<p class="mt-1 text-xs text-muted-foreground">
				Inference controls only. Training hyperparameters and learned weights are not editable here.
			</p>

			<div class="mt-4 grid gap-4 sm:grid-cols-2">
				<label class="text-xs font-medium text-muted-foreground">
					Confidence threshold
					<Input
						class="mt-1"
						max="1"
						min="0"
						onchange={(event) =>
							updateRouting('confidenceThreshold', Number(event.currentTarget.value))}
						step="0.01"
						type="number"
						value={nyxCognitiveStore.config.routing.confidenceThreshold}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Abstention threshold
					<Input
						class="mt-1"
						max="1"
						min="0"
						onchange={(event) =>
							updateRouting('abstentionThreshold', Number(event.currentTarget.value))}
						step="0.01"
						type="number"
						value={nyxCognitiveStore.config.routing.abstentionThreshold}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Maximum selected methods
					<Input
						class="mt-1"
						max="32"
						min="1"
						onchange={(event) =>
							updateRouting('maxSelectedMethods', Number(event.currentTarget.value))}
						type="number"
						value={nyxCognitiveStore.config.routing.maxSelectedMethods}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Tie-breaking behavior
					<select
						class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
						onchange={(event) =>
							updateRouting('tieBreak', event.currentTarget.value as NyxTieBreak)}
						value={nyxCognitiveStore.config.routing.tieBreak}
					>
						<option value={NyxTieBreak.PRIORITY}>Method priority</option>

						<option value={NyxTieBreak.SCORE}>Highest score</option>

						<option value={NyxTieBreak.STABLE_ID}>Stable method ID</option>
					</select>
				</label>
			</div>

			<label class="mt-4 block text-xs font-medium text-muted-foreground">
				Fallback method
				<select
					class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
					onchange={(event) => updateRouting('fallbackMethodId', event.currentTarget.value || null)}
					value={nyxCognitiveStore.config.routing.fallbackMethodId ?? ''}
				>
					<option value="">Abstain without fallback</option>

					{#each nyxCognitiveStore.config.methods as method (method.id)}
						<option value={method.id}>{method.name}</option>
					{/each}
				</select>
			</label>
		</section>
	</div>

	<section class="rounded-xl border border-border bg-background/60 p-4">
		<div class="flex flex-wrap items-start justify-between gap-3">
			<div>
				<h3 class="font-semibold">Thinking method registry</h3>

				<p class="mt-1 text-xs text-muted-foreground">
					Imported or manually registered methods remain configured until a runtime verifies them.
				</p>
			</div>

			<div class="flex w-full gap-2 sm:w-auto">
				<Input bind:value={methodId} class="min-w-0" placeholder="Stable method ID" />

				<Input bind:value={methodName} class="min-w-0" placeholder="Method name" />

				<Button onclick={addMethod} size="sm" variant="outline">
					<Plus class="size-icon-sm" /> Add
				</Button>
			</div>
		</div>

		<div class="mt-4 space-y-2">
			{#each nyxCognitiveStore.config.methods as method, index (method.id)}
				<div
					class="grid items-center gap-3 rounded-lg border border-border p-3 sm:grid-cols-[auto_minmax(0,1fr)_9rem_auto_auto]"
				>
					<input
						aria-label={`Enable ${method.name}`}
						checked={method.enabled}
						onchange={() => nyxCognitiveStore.toggleMethod(method.id)}
						type="checkbox"
					/>

					<div class="min-w-0">
						<p class="truncate text-sm font-medium">{method.name}</p>

						<p class="truncate text-xs text-muted-foreground">
							{method.id} - {method.status}
						</p>
					</div>

					<label class="text-xs text-muted-foreground">
						Method threshold
						<Input
							class="mt-1"
							max="1"
							min="0"
							onchange={(event) => updateMethodThreshold(method.id, event.currentTarget.value)}
							placeholder="Global"
							step="0.01"
							type="number"
							value={method.threshold ?? ''}
						/>
					</label>

					<div class="flex gap-1">
						<Button
							aria-label={`Move ${method.name} up`}
							disabled={index === 0}
							onclick={() => nyxCognitiveStore.moveMethod(method.id, -1)}
							size="icon-sm"
							variant="ghost"
						>
							<ArrowUp class="size-icon-sm" />
						</Button>

						<Button
							aria-label={`Move ${method.name} down`}
							disabled={index === nyxCognitiveStore.config.methods.length - 1}
							onclick={() => nyxCognitiveStore.moveMethod(method.id, 1)}
							size="icon-sm"
							variant="ghost"
						>
							<ArrowDown class="size-icon-sm" />
						</Button>
					</div>

					<Button
						aria-label={`Remove ${method.name}`}
						onclick={() => nyxCognitiveStore.removeMethod(method.id)}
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
					No methods registered. Import the live Thinking catalog or add stable IDs manually.
				</p>
			{/each}
		</div>
	</section>

	<div
		class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border p-4"
	>
		<div>
			<p class="font-medium">Portable Phase 3 manifest</p>

			<p class="text-xs text-muted-foreground">
				Export routing intent and evidence metadata without embedding learned weights.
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
