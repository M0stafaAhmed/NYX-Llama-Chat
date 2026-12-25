import { mount, tick, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { NYX_TRAINING_LOCALSTORAGE_KEY as key } from '#lib/constants/index.ts';
import { NyxDatasetFormat, NyxTrainingJobStatus, NyxTrainingResourceStatus } from '#lib/enums/index.ts';
import { nyxTrainingStore as store } from '#lib/stores/nyx-training.svelte.ts';
import { createDefaultNyxTrainingConfig, createDefaultNyxTrainingHyperparameters } from '#lib/utils/nyx-training.ts';
import Manager from '#lib/components/app/chat/ChatScreen/NyxTrainingManager.svelte';

const bridge = vi.hoisted(() => ({ startNyxTraining: vi.fn(), previewNyxTraining: vi.fn() }));
vi.mock('#lib/services/nyx-training.service.ts', () => ({
	...bridge, cancelNyxTraining: vi.fn(), getNyxTrainingStatus: async () => { throw new Error('offline'); }
}));
vi.mock('#lib/stores/index.ts', async () => ({
	nyxTrainingStore: (await import('#lib/stores/nyx-training.svelte.ts')).nyxTrainingStore,
	nyxCognitiveStore: { config: { checkpoints: [{ id: 'base', name: 'Base', path: 'base' }] } }
}));

const stamp = '2026-12-20T10:00:00.000Z';
function fixture() {
	const config = createDefaultNyxTrainingConfig();
	config.datasets.push({
		id: 'data', name: 'Data', path: 'data', createdAt: stamp, updatedAt: stamp,
		format: NyxDatasetFormat.JSONL, description: '', recordCount: null,
		status: NyxTrainingResourceStatus.CONFIGURED
	});
	config.jobs = ['one', 'two', 'history'].map((id, i) => ({
		id, name: id, createdAt: stamp, updatedAt: stamp, baseCheckpointId: 'base',
		datasetIds: ['data'], outputPath: 'out/' + id, outputCheckpointId: null,
		metrics: {}, startedAt: null, finishedAt: null,
		status: i === 2 ? NyxTrainingJobStatus.COMPLETED : NyxTrainingJobStatus.DRAFT,
		hyperparameters: { ...createDefaultNyxTrainingHyperparameters(), seed: i + 5,
			splitSeed: i + 71, allowGeneratedSplit: true, epochs: 7 }
	}));
	return config;
}

const target = document.createElement('div');
let component: ReturnType<typeof mount>;
let previous: string | null;
const saved = () => JSON.parse(localStorage.getItem(key)!);
const nameInput = () => target.querySelector<HTMLInputElement>('input[placeholder="Decision router fine-tune"]')!;
async function click(label: string) {
	const button = [...target.querySelectorAll('button')].find((el) =>
		(el.getAttribute('aria-label') || el.textContent).trim() === label
	);
	expect(button, label).toBeDefined();
	button!.click();
	await tick();
}
async function rename(value: string) {
	nameInput().value = value;
	nameInput().dispatchEvent(new Event('input', { bubbles: true }));
	await tick();
}
function load(config = fixture()) {
	localStorage.setItem(key, JSON.stringify(config));
	store.initialized = false;
	store.initialize();
}
beforeEach(() => {
	previous = localStorage.getItem(key);
	load();
	document.body.append(target);
	component = mount(Manager, { target });
});
afterEach(async () => {
	await unmount(component);
	target.remove();
	vi.restoreAllMocks();
	vi.clearAllMocks();
	if (previous === null) localStorage.removeItem(key);
	else localStorage.setItem(key, previous);
	store.config = createDefaultNyxTrainingConfig();
	store.initialized = false;
});

describe('NYX recoverable drafts', () => {
	it('does not publish a new draft if storage refuses the write', async () => {
		await rename('new draft');
		target.querySelector<HTMLInputElement>('[aria-label="Use Data in the draft job"]')!.click();
		await tick();
		const before = saved();
		vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota'); });
		await click('Save draft');
		expect(store.config).toEqual(before);
		expect(saved()).toEqual(before);
		expect(nameInput().value).toBe('new draft');
		expect(target.textContent).toContain('Unable to save draft');
	});
	it('restores both seeds and all editable fields and isolates updates and copies', async () => {
		await click('Reopen one');
		expect(nameInput().value).toBe('one');
		await rename('edited');
		await click('Update draft');
		const original = fixture().jobs;
		expect(saved().jobs[0]).toEqual({ ...original[0], name: 'edited', updatedAt: expect.any(String) });
		expect(saved().jobs.slice(1)).toEqual(original.slice(1));
		await click('Reopen two');
		await click('Save as copy');
		const copy = saved().jobs[3];
		expect(copy.id).not.toBe('two');
		expect(copy).toEqual({ ...original[1], id: copy.id, createdAt: expect.any(String), updatedAt: expect.any(String) });
		expect(saved().jobs.slice(1, 3)).toEqual(original.slice(1));
		expect(bridge.startNyxTraining).not.toHaveBeenCalled();
	});
	it('keeps edits when switching is cancelled and clears a late preview', async () => {
		await click('Reopen one');
		await rename('unsaved');
		vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
		await click('Reopen two');
		expect(nameInput().value).toBe('unsaved');
		let resolvePreview!: (result: unknown) => void;
		const pending = new Promise((resolve) => { resolvePreview = resolve; });
		bridge.previewNyxTraining.mockReturnValueOnce(pending);
		await click('Preview holdout');
		expect(bridge.previewNyxTraining).toHaveBeenCalledOnce();
		await click('Reopen two');
		resolvePreview({ ok: true, dataset: { evaluation: { status: 'not_evaluated' } } });
		await tick();
		await tick();
		expect(nameInput().value).toBe('two');
		expect(target.textContent).not.toContain('Holdout: none');
	});
	it('retains the stored and in-memory versions on validation or storage failure', async () => {
		await click('Reopen one');
		const before = saved();
		await rename('');
		await click('Update draft');
		expect(target.querySelector('[role=alert]')).toBeTruthy();
		expect(saved()).toEqual(before);
		await rename('retry');
		vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota'); });
		await click('Update draft');
		expect(target.textContent).toContain('Unable to save draft');
		expect(nameInput().value).toBe('retry');
		expect(saved()).toEqual(before);
		expect(store.config).toEqual(before);
	});
	it('blocks blank numeric inputs on blur/save without coercing to 0', async () => {
		await click('Reopen one');
		const before = saved();
		const splitInput = Array.from(target.querySelectorAll('input[type="number"]')).find(
			(el) => (el as HTMLInputElement).step === '0.01' && (el as HTMLInputElement).max === '0.5'
		) as HTMLInputElement;
		expect(splitInput).toBeTruthy();
		splitInput.value = '';
		splitInput.dispatchEvent(new Event('input', { bubbles: true }));
		await tick();
		expect(splitInput.value).toBe('');
		await click('Update draft');
		expect(target.querySelector('[role=alert]')).toBeTruthy();
		expect(saved()).toEqual(before);
	});
	it('surfaces dangling IDs without changing history or silently replacing references', async () => {
		const config = fixture();
		config.jobs[0].datasetIds = ['lost-data'];
		config.jobs[0].baseCheckpointId = 'lost-model';
		load(config);
		await tick();
		expect(store.config.jobs).toEqual(config.jobs);
		await click('Reopen one');
		expect(target.textContent).toContain('lost-data');
		expect(target.textContent).toContain('lost-model');
		await click('Update draft');
		expect(target.querySelector('[role=alert]')).toBeTruthy();
		expect(saved()).toEqual(config);
		expect(bridge.startNyxTraining).not.toHaveBeenCalled();
	});
});
