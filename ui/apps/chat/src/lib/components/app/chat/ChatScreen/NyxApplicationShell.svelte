<script lang="ts">
	import { NYX_SECTIONS } from './nyx-sections.ts';
	import NyxSectionContent from './NyxSectionContent.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Boxes, CheckCircle2, MessageSquare, Plus, Sparkles, Undo2 } from '@lucide/svelte';
	import {
		conversationsStore,
		modelsStore,
		nyxCognitiveStore,
		nyxInterfaceStore,
		nyxModelKnowledgeStore,
		nyxTrainingStore,
		nyxWorkstationStore,
		serverStore
	} from '#lib/stores/index.ts';
	import type { NyxWorkspaceView } from '#lib/stores/nyx-interface.svelte.ts';
	import { page } from '$app/state';
	import { onMount, untrack } from 'svelte';
	import type { Snippet } from 'svelte';

	/**
   * Application shell. The routed content (`children`) is always rendered through the same
   * element path in both modes, so toggling the interface never remounts the chat session.
   * Native mode: wrappers use `display: contents` and add no chrome.
   */
	let { children }: { children?: Snippet } = $props();

	// height of the NYX header; the chat screen subtracts it from its viewport-height minimum
	const NYX_HEADER_HEIGHT = '3.5rem';

	const isNyx = $derived(nyxInterfaceStore.mode === 'nyx');
	const view = $derived(nyxInterfaceStore.view);
	const selected = $derived(NYX_SECTIONS.find((section) => section.id === view));

	let lastConversationId: string | undefined = untrack(() => page.params.id);
	let runtimeModelError = $state('');
	const runtimeModel = $derived(modelsStore.selectedModel);
	const runtimeModelBusy = $derived(
		runtimeModel
			? modelsStore.isModelLoading(runtimeModel.id) ||
				modelsStore.status.isOperationInProgress(runtimeModel.id)
			: false
	);

	onMount(() => {
		nyxWorkstationStore.initialize();
		nyxModelKnowledgeStore.initialize();
		nyxCognitiveStore.initialize();
		nyxTrainingStore.initialize();
		void modelsStore
			.fetch()
			.then(() => modelsStore.ensureFirstModelSelected())
			.catch((cause) => {
				runtimeModelError =
					cause instanceof Error ? cause.message : 'Unable to discover runtime models.';
			});
	});

	// opening or switching a conversation brings the chat workspace forward; the mode is untouched
	$effect(() => {
		const id = page.params.id;

		untrack(() => {
			if (id === lastConversationId) return;

			lastConversationId = id;

			if (nyxInterfaceStore.mode === 'nyx') nyxInterfaceStore.setView('chat');
		});
	});

	function select(id: NyxWorkspaceView): void {
		nyxInterfaceStore.setView(id);
	}

	function newConversation(): void {
		nyxInterfaceStore.setView('chat');
		conversationsStore.openNewChat();
	}

	async function selectRuntimeModel(event: Event): Promise<void> {
		const modelId = (event.currentTarget as HTMLSelectElement).value;

		if (!modelId || modelId === modelsStore.selectedModelId) return;

		runtimeModelError = '';

		try {
			const previouslyLoaded = [...modelsStore.loadedModelIds];

			await modelsStore.selectModelById(modelId, { recordRecent: true });

			if (!serverStore.isRouterMode) return;

			// Load the requested model before releasing the previous one. The router's
			// --models-max 1 policy can evict the idle model itself; the explicit unload
			// below also keeps the workstation state deterministic when the limit is higher.
			await modelsStore.status.ensureLoaded(modelId);

			for (const loadedModelId of previouslyLoaded) {
				if (loadedModelId !== modelId && modelsStore.isModelLoaded(loadedModelId)) {
					await modelsStore.status.unload(loadedModelId);
				}
			}
		} catch (cause) {
			runtimeModelError =
				cause instanceof Error ? cause.message : 'Unable to switch the runtime model.';
		}
	}
</script>

<div class={isNyx ? 'flex min-h-dvh flex-col' : 'contents'}>
	{#if isNyx}
		<header
			class="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-violet-500/25 bg-gradient-to-r from-violet-500/15 via-neutral-950 to-neutral-950 pr-4 pl-16 text-neutral-50 md:pl-4"
		>
			<div class="flex min-w-0 items-center gap-3">
				<div class="grid size-8 shrink-0 place-items-center rounded-lg bg-violet-500/20 text-violet-300">
					<Sparkles class="size-icon-md" />
				</div>

				<div class="min-w-0">
					<p class="truncate text-sm font-semibold">NYX Workstation</p>

					<p class="truncate text-xs text-neutral-400">
						Active profile: {nyxWorkstationStore.activeProfile.name}
					</p>
				</div>
			</div>

			<div class="flex shrink-0 items-center gap-2">
				<label class="hidden text-xs text-neutral-400 lg:block" for="nyx-runtime-model">Model</label>

				<select
					aria-label="Runtime model"
					class="max-w-56 rounded-md border border-white/15 bg-neutral-900 px-2 py-1.5 text-xs text-neutral-100 outline-none transition-colors hover:border-violet-400/50 focus:border-violet-400 disabled:cursor-wait disabled:opacity-60"
					disabled={modelsStore.loading || modelsStore.updating || runtimeModelBusy}
					id="nyx-runtime-model"
					onchange={selectRuntimeModel}
					value={modelsStore.selectedModelId ?? ''}
				>
					{#if modelsStore.models.length === 0}
						<option value="">No runtime models</option>
					{:else}
						{#each modelsStore.getVisibleModels() as model (model.id)}
							<option value={model.id}>{model.name}</option>
						{/each}
					{/if}
				</select>

				{#if runtimeModelBusy}
					<span class="hidden text-xs text-violet-300 md:inline">Switching…</span>
				{:else if runtimeModelError}
					<span class="hidden max-w-48 truncate text-xs text-red-300 md:inline" title={runtimeModelError}
						>Switch failed</span
					>
				{/if}

				<Button
					aria-label="Return to Native Chat"
					onclick={() => nyxInterfaceStore.returnToNative()}
					size="sm"
					variant="outline"
				>
					<Undo2 class="size-icon-sm" />

					<span class="hidden sm:inline">Return to Native Chat</span>

					<span class="sm:hidden">Native</span>
				</Button>
			</div>
		</header>
	{/if}

	<div class={isNyx ? 'flex min-h-0 flex-1 flex-col md:flex-row' : 'contents'}>
		{#if isNyx}
			<nav
				aria-label="NYX workstation navigation"
				class="flex shrink-0 gap-1 overflow-x-auto bg-neutral-950 p-2 text-neutral-50 md:sticky md:top-14 md:h-[calc(100dvh-3.5rem)] md:w-60 md:flex-col md:overflow-x-visible md:overflow-y-auto md:p-4"
			>
				<button
					class="flex shrink-0 items-center gap-3 rounded-lg bg-violet-600 px-3 py-2.5 text-left text-sm font-medium text-white transition-colors hover:bg-violet-500"
					onclick={newConversation}
					type="button"
				>
					<Plus class="size-icon-md shrink-0" />

					New conversation
				</button>

				<button
					aria-current={view === 'chat' ? 'page' : undefined}
					class={[
						'flex shrink-0 items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors',
						view === 'chat'
							? 'bg-violet-500/20 text-white'
							: 'text-neutral-400 hover:bg-white/5 hover:text-neutral-100'
					]}
					onclick={() => select('chat')}
					type="button"
				>
					<MessageSquare class="size-icon-md shrink-0" />

					Chat workspace
				</button>

				{#each NYX_SECTIONS as section (section.id)}
					{@const SectionIcon = section.icon}
					<button
						aria-current={view === section.id ? 'page' : undefined}
						class={[
							'flex shrink-0 items-start gap-3 rounded-lg px-3 py-2.5 text-left transition-colors',
							view === section.id
								? 'bg-violet-500/20 text-white'
								: 'text-neutral-400 hover:bg-white/5 hover:text-neutral-100'
						]}
						onclick={() => select(section.id)}
						type="button"
					>
						<SectionIcon class="mt-0.5 size-icon-md shrink-0" />

						<span class="min-w-0">
							<span class="block text-sm font-medium whitespace-nowrap md:whitespace-normal"
								>{section.title}</span
							>

							<span class="mt-0.5 hidden text-xs text-neutral-500 md:block">
								Phase {section.phase}{section.phase > 4 ? ' (planned)' : ''}
							</span>
						</span>
					</button>
				{/each}

				<div class="mt-auto hidden rounded-xl border border-white/10 bg-white/5 p-3 md:block">
					<div class="flex items-center gap-2 text-xs font-medium text-emerald-300">
						<CheckCircle2 class="size-icon-sm" /> Phases 1-4 active
					</div>

					<button
						class="mt-3 flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-neutral-300 transition-colors hover:bg-white/5 hover:text-white"
						onclick={() => nyxInterfaceStore.returnToNative()}
						type="button"
					>
						<Undo2 class="size-icon-sm" /> Return to Native Chat
					</button>
				</div>
			</nav>
		{/if}

		<!-- Routed content: same position in both modes, hidden (not unmounted) behind a workstation
         section. Viewport fix: on md+ the chat screen reads --chat-tabs-offset in its min-height,
         so the header height is subtracted there; on phones the header and the horizontal nav
         (about 7rem together) are cancelled with a negative bottom margin, which the chat's
         bottom padding absorbs. -->
		<div
			style:--chat-tabs-offset={isNyx && view === 'chat' ? NYX_HEADER_HEIGHT : undefined}
			class={isNyx ? (view === 'chat' ? 'min-w-0 flex-1 max-md:-mb-28' : 'hidden') : 'contents'}
		>
			{@render children?.()}
		</div>

		{#if isNyx && view !== 'chat'}
			<main class="min-w-0 flex-1 bg-background p-5 md:p-7">
				<header class="border-b border-border pb-5">
					<div
						class="flex items-center gap-2 text-xs font-medium tracking-wider text-violet-400 uppercase"
					>
						<Boxes class="size-icon-sm" /> Phase {selected?.phase}
					</div>

					<h2 class="mt-2 text-2xl font-semibold">{selected?.title}</h2>

					<p class="mt-1 max-w-3xl text-sm text-muted-foreground">{selected?.description}</p>
				</header>

				<div class="mt-6">
					{#if selected}
						<NyxSectionContent section={selected.id} />
					{/if}
				</div>
			</main>
		{/if}
	</div>
</div>
