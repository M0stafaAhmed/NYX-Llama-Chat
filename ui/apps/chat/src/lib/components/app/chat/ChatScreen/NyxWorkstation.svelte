<script lang="ts">
	import NyxCognitiveDiagnostics from './NyxCognitiveDiagnostics.svelte';
	import NyxCognitiveManager from './NyxCognitiveManager.svelte';
	import NyxModelKnowledgeManager from './NyxModelKnowledgeManager.svelte';
	import NyxProfileManager from './NyxProfileManager.svelte';
	import NyxTrainingManager from './NyxTrainingManager.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import {
		Activity,
		Boxes,
		BrainCircuit,
		CheckCircle2,
		ChevronRight,
		Database,
		FlaskConical,
		Gauge,
		Settings2,
		Sparkles
	} from '@lucide/svelte';
	import {
		chatStore,
		nyxCognitiveStore,
		nyxInterfaceStore,
		nyxModelKnowledgeStore,
		nyxTrainingStore,
		nyxWorkstationStore
	} from '#lib/stores/index.ts';
	import { onMount } from 'svelte';

	type Section = 'foundation' | 'models' | 'cognition' | 'training' | 'evaluation' | 'runtime';

	const phases: {
		description: string;
		icon: typeof Settings2;
		id: Section;
		phase: number;
		title: string;
	}[] = [
		{
			description: 'Profiles, operating prompts and configuration ownership',
			icon: Settings2,
			id: 'foundation',
			phase: 1,
			title: 'Foundation'
		},
		{
			description: 'Models, checkpoints and knowledge sources',
			icon: Database,
			id: 'models',
			phase: 2,
			title: 'Models and knowledge'
		},
		{
			description: 'Decision routing and bounded method selection',
			icon: BrainCircuit,
			id: 'cognition',
			phase: 3,
			title: 'Cognitive engine'
		},
		{
			description: 'Supervised datasets, jobs and hyperparameters',
			icon: FlaskConical,
			id: 'training',
			phase: 4,
			title: 'Training laboratory'
		},
		{
			description: 'Ablations, metrics and checkpoint promotion',
			icon: Activity,
			id: 'evaluation',
			phase: 5,
			title: 'Evaluation laboratory'
		},
		{
			description: 'Launch profiles, resources and production health',
			icon: Gauge,
			id: 'runtime',
			phase: 6,
			title: 'Runtime and production'
		}
	];

	let activeSection = $state<Section>('foundation');
	let applyStatus = $state('');
	let open = $state(false);
	let selectedPhase = $derived(phases.find((phase) => phase.id === activeSection) ?? phases[0]);

	onMount(() => {
		nyxWorkstationStore.initialize();
		nyxModelKnowledgeStore.initialize();
		nyxCognitiveStore.initialize();
		nyxTrainingStore.initialize();
	});

	async function applyProfile(): Promise<void> {
		const profile = nyxWorkstationStore.activeProfile;

		applyStatus = '';

		try {
			if (profile.prompt.trim()) {
				await chatStore.saveSystemPrompt(profile.prompt);
				applyStatus = `Applied ${profile.name} to this chat.`;
			} else {
				await chatStore.removeSystemPrompt();
				applyStatus = 'Removed the additional operating prompt from this chat.';
			}
		} catch (cause) {
			applyStatus =
				cause instanceof Error ? cause.message : 'Unable to apply the operating profile.';
		}
	}
</script>

<!-- Entry point of the native interface only; the NYX interface has its own application shell -->
{#if nyxInterfaceStore.mode === 'native'}
	<div
		class="pointer-events-auto mx-auto mb-2 flex w-full max-w-3xl items-center justify-between gap-3 rounded-xl border border-violet-500/25 bg-gradient-to-r from-violet-500/10 via-background to-background px-4 py-3 shadow-sm"
	>
		<div class="min-w-0">
			<div class="flex items-center gap-2">
				<Sparkles class="size-icon-md text-violet-400" />

				<p class="font-semibold">NYX Workstation</p>

				<span class="rounded-full bg-emerald-500/15 px-2 py-0.5 text-xs text-emerald-400"
					>Phase 5</span
				>
			</div>

			<p class="mt-1 truncate text-xs text-muted-foreground">
				Active: {nyxWorkstationStore.activeProfile.name}
			</p>

			{#if applyStatus}<p class="mt-1 text-xs text-violet-300" role="status">{applyStatus}</p>{/if}
		</div>

		<div class="flex shrink-0 gap-2">
			<Button onclick={() => nyxInterfaceStore.activate()} size="sm" variant="outline">Apply</Button
			>

			<Button onclick={() => (open = true)} size="sm">
				Open <ChevronRight class="size-icon-sm" />
			</Button>
		</div>
	</div>
{/if}

<Dialog.Root bind:open>
	<Dialog.Content
		class="flex h-[calc(100dvh-4rem)]! w-[calc(100vw-4rem)]! max-w-360! flex-col overflow-hidden p-0 md:grid md:grid-cols-[17rem_minmax(0,1fr)]"
		showCloseButton
	>
		<Dialog.Title class="sr-only">NYX Workstation</Dialog.Title>

		<aside class="flex min-h-0 flex-col bg-neutral-950 p-4 text-neutral-50">
			<div class="flex items-center gap-3 px-2 py-2">
				<div class="grid size-10 place-items-center rounded-xl bg-violet-500/20 text-violet-300">
					<Sparkles class="size-5" />
				</div>

				<div>
					<p class="font-semibold">NYX Workstation</p>

					<p class="text-xs text-neutral-400">Local AI control plane</p>
				</div>
			</div>

			<nav aria-label="NYX workstation phases" class="mt-5 space-y-1 overflow-y-auto">
				{#each phases as phase (phase.id)}
					{@const PhaseIcon = phase.icon}
					<button
						class={[
							'flex w-full items-start gap-3 rounded-lg px-3 py-3 text-left transition-colors',
							activeSection === phase.id
								? 'bg-violet-500/18 text-white'
								: 'text-neutral-400 hover:bg-white/5 hover:text-neutral-100'
						]}
						onclick={() => (activeSection = phase.id)}
						type="button"
					>
						<PhaseIcon class="mt-0.5 size-icon-md shrink-0" />

						<span class="min-w-0">
							<span class="block text-sm font-medium">{phase.title}</span>

							<span class="mt-0.5 block text-xs text-neutral-500">Phase {phase.phase}</span>
						</span>
					</button>
				{/each}
			</nav>

			<div class="mt-auto rounded-xl border border-white/10 bg-white/5 p-3">
				<div class="flex items-center gap-2 text-xs font-medium text-emerald-300">
					<CheckCircle2 class="size-icon-sm" /> Phases 1-4 active
				</div>

				<p class="mt-2 text-xs text-neutral-500">
					Later phases remain visible without pretending their controls are live.
				</p>
			</div>
		</aside>

		<main class="min-h-0 overflow-y-auto bg-background p-5 md:p-7">
			<header class="border-b border-border pb-5 pr-8">
				<div
					class="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-violet-400"
				>
					<Boxes class="size-icon-sm" /> Phase {selectedPhase.phase}
				</div>

				<h2 class="mt-2 text-2xl font-semibold">{selectedPhase.title}</h2>

				<p class="mt-1 max-w-3xl text-sm text-muted-foreground">{selectedPhase.description}</p>
			</header>

			<div class="mt-6">
				{#if activeSection === 'foundation'}
					<div class="mb-5 grid gap-3 sm:grid-cols-3">
						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Configuration</p>

							<p class="mt-1 font-semibold">Browser local</p>
						</div>

						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Operating prompts</p>

							<p class="mt-1 font-semibold">Selectable</p>
						</div>

						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Chat integration</p>

							<p class="mt-1 font-semibold">Explicit apply</p>
						</div>
					</div>

					<NyxProfileManager onApply={applyProfile} />
				{:else if activeSection === 'models'}
					<div class="mb-5 grid gap-3 sm:grid-cols-3">
						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Checkpoints</p>

							<p class="mt-1 font-semibold">
								{nyxModelKnowledgeStore.config.checkpoints.length} registered
							</p>
						</div>

						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Active selection</p>

							<p class="mt-1 truncate font-semibold">
								{nyxModelKnowledgeStore.activeCheckpoint?.name ?? 'None'}
							</p>
						</div>

						<div class="rounded-xl border border-border bg-muted/30 p-4">
							<p class="text-xs text-muted-foreground">Knowledge sources</p>

							<p class="mt-1 font-semibold">
								{nyxModelKnowledgeStore.config.knowledgeSources.length} registered
							</p>
						</div>
					</div>

					<NyxModelKnowledgeManager />
				{:else if activeSection === 'cognition'}
					<NyxCognitiveManager />

					<div class="mt-5 rounded-xl border border-border bg-muted/30 p-4">
						<p class="font-medium">Evaluation evidence</p>

						<p class="mt-1 text-sm text-muted-foreground">
							Import an existing evaluation report to inspect recorded status and method rankings.
							The report is evidence, not proof that the selected checkpoint is currently loaded.
						</p>
					</div>

					<NyxCognitiveDiagnostics />
				{:else if activeSection === 'training'}
					<NyxTrainingManager />
				{:else if activeSection === 'evaluation'}
					<div class="mb-5 rounded-xl border border-border bg-muted/30 p-4">
						<p class="font-medium">Phase 1 evidence viewer</p>

						<p class="mt-1 text-sm text-muted-foreground">
							The existing offline diagnostics viewer stays available. Evaluation job control and
							checkpoint promotion arrive in Phase 5.
						</p>
					</div>

					<NyxCognitiveDiagnostics />
				{:else}
					{@const SelectedPhaseIcon = selectedPhase.icon}
					<div
						class="grid min-h-80 place-items-center rounded-2xl border border-dashed border-border bg-muted/20 p-8 text-center"
					>
						<div class="max-w-lg">
							<SelectedPhaseIcon class="mx-auto size-10 text-violet-400" />

							<h3 class="mt-4 text-lg font-semibold">Planned for Phase {selectedPhase.phase}</h3>

							<p class="mt-2 text-sm text-muted-foreground">
								The workstation navigation and state boundary are ready. This phase is intentionally
								not wired to placeholder backend actions.
							</p>
						</div>
					</div>
				{/if}
			</div>
		</main>
	</Dialog.Content>
</Dialog.Root>
