<script lang="ts">
	import { NYX_SECTIONS } from './nyx-sections.ts';
	import NyxCognitiveDiagnostics from './NyxCognitiveDiagnostics.svelte';
	import NyxCognitiveManager from './NyxCognitiveManager.svelte';
	import NyxModelKnowledgeManager from './NyxModelKnowledgeManager.svelte';
	import NyxProfileManager from './NyxProfileManager.svelte';
	import NyxTrainingManager from './NyxTrainingManager.svelte';
	import { chatStore, nyxModelKnowledgeStore, nyxWorkstationStore } from '#lib/stores/index.ts';
	import type { NyxSection } from '#lib/stores/nyx-interface.svelte.ts';

	let { section }: { section: NyxSection } = $props();

	let applyStatus = $state('');
	let selectedPhase = $derived(NYX_SECTIONS.find((item) => item.id === section) ?? NYX_SECTIONS[0]);

	// Operating prompt management only. Interface activation lives in nyxInterfaceStore.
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

{#if section === 'foundation'}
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

	{#if applyStatus}
		<p class="mb-3 text-xs text-violet-300" role="status">{applyStatus}</p>
	{/if}

	<NyxProfileManager onApply={applyProfile} />
{:else if section === 'models'}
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
{:else if section === 'cognition'}
	<NyxCognitiveManager />

	<div class="mt-5 rounded-xl border border-border bg-muted/30 p-4">
		<p class="font-medium">Evaluation evidence</p>

		<p class="mt-1 text-sm text-muted-foreground">
			Import an existing evaluation report to inspect recorded status and method rankings. The
			report is evidence, not proof that the selected checkpoint is currently loaded.
		</p>
	</div>

	<NyxCognitiveDiagnostics />
{:else if section === 'training'}
	<NyxTrainingManager />
{:else if section === 'evaluation'}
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
				The workstation navigation and state boundary are ready. This phase is intentionally not
				wired to placeholder backend actions.
			</p>
		</div>
	</div>
{/if}
