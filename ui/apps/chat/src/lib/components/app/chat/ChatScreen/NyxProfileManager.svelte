<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import { Copy, Download, FilePlus2, FileUp, Save, Trash2, Upload } from '@lucide/svelte';
	import {
		NYX_NATIVE_PROFILE_ID,
		NYX_PROFILE_DESCRIPTION_MAX_CHARS,
		NYX_PROFILE_FILE_MAX_BYTES,
		NYX_PROFILE_NAME_MAX_CHARS,
		NYX_PROFILE_PROMPT_MAX_CHARS
	} from '#lib/constants/index.ts';
	import { nyxWorkstationStore } from '#lib/stores/index.ts';
	import type { NyxOperatingProfile } from '#lib/types/index.ts';
	import {
		parseNyxOperatingProfile,
		parseNyxWorkstationConfig,
		readNyxPromptFile
	} from '#lib/utils/nyx-workstation.ts';

	interface Props {
		onApply: () => Promise<void>;
	}

	let { onApply }: Props = $props();

	let draft = $state<NyxOperatingProfile>($state.snapshot(nyxWorkstationStore.activeProfile));
	let error = $state('');
	let notice = $state('');
	let promptInput = $state<HTMLInputElement>();
	let configInput = $state<HTMLInputElement>();
	let isNative = $derived(draft.id === NYX_NATIVE_PROFILE_ID);
	let isDirty = $derived(
		!isNative && JSON.stringify(draft) !== JSON.stringify(nyxWorkstationStore.activeProfile)
	);

	$effect(() => {
		const activeProfile = nyxWorkstationStore.activeProfile;

		draft = $state.snapshot(activeProfile);
		error = '';
		notice = '';
	});

	function createProfile(profile: NyxOperatingProfile): void {
		try {
			nyxWorkstationStore.addProfile(profile);
			notice = `Created ${profile.name}.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to create operating profile.';
		}
	}

	function createBlankProfile(): void {
		const timestamp = new Date().toISOString();

		createProfile({
			createdAt: timestamp,
			description: '',
			id: crypto.randomUUID(),
			name: `Operating profile ${nyxWorkstationStore.config.profiles.length}`,
			prompt: '',
			source: { kind: 'manual' },
			updatedAt: timestamp
		});
	}

	function deleteProfile(): void {
		if (isNative || !confirm(`Delete operating profile "${draft.name}"?`)) return;

		nyxWorkstationStore.deleteProfile(draft.id);
		notice = 'Operating profile deleted.';
	}

	function download(name: string, content: string): void {
		const url = URL.createObjectURL(new Blob([content], { type: 'application/json' }));
		const link = document.createElement('a');

		link.download = name;
		link.href = url;
		link.click();
		URL.revokeObjectURL(url);
	}

	function duplicateProfile(): void {
		const timestamp = new Date().toISOString();

		createProfile({
			...$state.snapshot(draft),
			createdAt: timestamp,
			id: crypto.randomUUID(),
			name: `${draft.name} copy`.slice(0, NYX_PROFILE_NAME_MAX_CHARS),
			source: { kind: 'manual' },
			updatedAt: timestamp
		});
	}

	function exportConfiguration(): void {
		download(
			'nyx-workstation-config.json',
			JSON.stringify($state.snapshot(nyxWorkstationStore.config), null, 2)
		);
	}

	async function importConfiguration(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		try {
			if (file.size > NYX_PROFILE_FILE_MAX_BYTES)
				throw new Error('Workstation configuration files must be 512 KiB or smaller.');

			const config = parseNyxWorkstationConfig(JSON.parse(await file.text()));

			nyxWorkstationStore.replaceConfig(config);
			notice = `Imported ${config.profiles.length} operating profiles.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to import configuration.';
		}
	}

	async function importPrompt(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		try {
			const prompt = await readNyxPromptFile(file);
			const timestamp = new Date().toISOString();
			const baseName = file.name.replace(/\.[^.]+$/, '').trim() || 'Imported operating prompt';

			createProfile({
				createdAt: timestamp,
				description: `Imported from ${file.name}`.slice(0, NYX_PROFILE_DESCRIPTION_MAX_CHARS),
				id: crypto.randomUUID(),
				name: baseName.slice(0, NYX_PROFILE_NAME_MAX_CHARS),
				prompt,
				source: { fileName: file.name.slice(0, NYX_PROFILE_NAME_MAX_CHARS), kind: 'file' },
				updatedAt: timestamp
			});
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to import operating prompt.';
		}
	}

	function saveProfile(): void {
		try {
			const profile = parseNyxOperatingProfile({
				...$state.snapshot(draft),
				updatedAt: new Date().toISOString()
			});

			nyxWorkstationStore.updateProfile(profile);
			notice = `Saved ${profile.name}.`;
			error = '';
		} catch (cause) {
			error = cause instanceof Error ? cause.message : 'Unable to save operating profile.';
		}
	}

	function selectProfile(event: Event): void {
		nyxWorkstationStore.selectProfile((event.currentTarget as HTMLSelectElement).value);
	}
</script>

<div class="space-y-5">
	<div class="grid gap-4 xl:grid-cols-[minmax(14rem,0.75fr)_minmax(0,1.65fr)]">
		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex items-start justify-between gap-3">
				<div>
					<h3 class="font-semibold">Operating profiles</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Select the instructions NYX should use instead of binding the interface to one file.
					</p>
				</div>

				<span class="rounded-full bg-violet-500/15 px-2 py-1 text-xs text-violet-300">Local</span>
			</div>

			<label class="mt-4 block text-xs font-medium text-muted-foreground" for="nyx-profile-select"
				>Active profile</label
			>

			<select
				class="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
				id="nyx-profile-select"
				onchange={selectProfile}
				value={nyxWorkstationStore.config.activeProfileId}
			>
				{#each nyxWorkstationStore.config.profiles as profile (profile.id)}
					<option value={profile.id}>{profile.name}</option>
				{/each}
			</select>

			<div class="mt-4 grid grid-cols-2 gap-2">
				<Button onclick={createBlankProfile} size="sm" variant="outline">
					<FilePlus2 class="size-icon-sm" /> New
				</Button>

				<Button onclick={() => promptInput?.click()} size="sm" variant="outline">
					<FileUp class="size-icon-sm" /> Import prompt
				</Button>

				<Button onclick={duplicateProfile} size="sm" variant="outline">
					<Copy class="size-icon-sm" /> Duplicate
				</Button>

				<Button disabled={isNative} onclick={deleteProfile} size="sm" variant="outline">
					<Trash2 class="size-icon-sm" /> Delete
				</Button>
			</div>

			<div class="mt-5 border-t border-border pt-4">
				<p class="text-xs font-medium text-muted-foreground">Portable configuration</p>

				<div class="mt-2 grid grid-cols-2 gap-2">
					<Button onclick={exportConfiguration} size="sm" variant="ghost">
						<Download class="size-icon-sm" /> Export
					</Button>

					<Button onclick={() => configInput?.click()} size="sm" variant="ghost">
						<Upload class="size-icon-sm" /> Import
					</Button>
				</div>
			</div>
		</section>

		<section class="rounded-xl border border-border bg-background/60 p-4">
			<div class="flex flex-wrap items-start justify-between gap-3">
				<div>
					<h3 class="font-semibold">Profile editor</h3>

					<p class="mt-1 text-xs text-muted-foreground">
						Changes stay in this browser until you export them.
					</p>
				</div>

				<div class="flex gap-2">
					<Button disabled={!isDirty} onclick={saveProfile} size="sm" variant="outline">
						<Save class="size-icon-sm" /> Save
					</Button>

					<Button onclick={onApply} size="sm">Apply to chat</Button>
				</div>
			</div>

			<div class="mt-4 grid gap-4 sm:grid-cols-2">
				<label class="text-xs font-medium text-muted-foreground">
					Name
					<Input
						bind:value={draft.name}
						class="mt-1"
						disabled={isNative}
						maxlength={NYX_PROFILE_NAME_MAX_CHARS}
					/>
				</label>

				<label class="text-xs font-medium text-muted-foreground">
					Source
					<Input
						class="mt-1"
						disabled
						value={draft.source.kind === 'file' ? draft.source.fileName : draft.source.kind}
					/>
				</label>
			</div>

			<label class="mt-4 block text-xs font-medium text-muted-foreground">
				Description
				<Input
					bind:value={draft.description}
					class="mt-1"
					disabled={isNative}
					maxlength={NYX_PROFILE_DESCRIPTION_MAX_CHARS}
				/>
			</label>

			<label class="mt-4 block text-xs font-medium text-muted-foreground">
				Operating prompt
				<Textarea
					bind:value={draft.prompt}
					class="mt-1 min-h-64 resize-y font-mono text-xs"
					disabled={isNative}
					maxlength={NYX_PROFILE_PROMPT_MAX_CHARS}
					placeholder="Import NYX.md or write a new operating prompt..."
				/>
			</label>

			<div class="mt-2 flex items-center justify-between gap-3 text-xs text-muted-foreground">
				<span>{draft.prompt.length.toLocaleString()} characters</span>

				{#if isDirty}<span>Unsaved changes</span>{/if}
			</div>
		</section>
	</div>

	{#if notice}<p class="text-sm text-emerald-400" role="status">{notice}</p>{/if}

	{#if error}<p class="text-sm text-destructive" role="alert">{error}</p>{/if}
</div>

<input
	bind:this={promptInput}
	accept=".md,.txt,text/markdown,text/plain"
	class="sr-only"
	onchange={importPrompt}
	type="file"
/>
<input
	bind:this={configInput}
	accept=".json,application/json"
	class="sr-only"
	onchange={importConfiguration}
	type="file"
/>
