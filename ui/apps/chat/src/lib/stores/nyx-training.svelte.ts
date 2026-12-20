import {
	NYX_TRAINING_DATASET_LIMIT,
	NYX_TRAINING_JOB_LIMIT,
	NYX_TRAINING_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { NyxTrainingJobStatus } from '#lib/enums/index.ts';
import type { NyxTrainingConfig, NyxTrainingDataset, NyxTrainingJob } from '#lib/types/index.ts';
import {
	createDefaultNyxTrainingConfig,
	parseNyxTrainingConfig,
	parseNyxTrainingDataset,
	parseNyxTrainingJob
} from '#lib/utils/nyx-training.ts';
import { browser } from '$app/env';

class NyxTrainingStore {
	config = $state<NyxTrainingConfig>(createDefaultNyxTrainingConfig());
	initialized = $state(false);

	get activeJob(): NyxTrainingJob | null {
		return this.config.jobs.find(({ id }) => id === this.config.activeJobId) ?? null;
	}

	addDataset(value: NyxTrainingDataset): void {
		if (this.config.datasets.length >= NYX_TRAINING_DATASET_LIMIT)
			throw new Error(`A maximum of ${NYX_TRAINING_DATASET_LIMIT} datasets is supported.`);

		const dataset = parseNyxTrainingDataset(value);

		if (this.config.datasets.some(({ id }) => id === dataset.id))
			throw new Error('A training dataset with this id already exists.');

		this.config.datasets.push(dataset);
		this.persist();
	}

	addJob(value: NyxTrainingJob): void {
		if (this.config.jobs.length >= NYX_TRAINING_JOB_LIMIT)
			throw new Error(`A maximum of ${NYX_TRAINING_JOB_LIMIT} training jobs is supported.`);

		const job = parseNyxTrainingJob(value);

		if (this.config.jobs.some(({ id }) => id === job.id))
			throw new Error('A training job with this id already exists.');

		const datasetIds = new Set(this.config.datasets.map(({ id }) => id));

		if (job.datasetIds.some((id) => !datasetIds.has(id)))
			throw new Error('Training job references an unknown dataset.');

		this.config.jobs.push(job);
		this.config.activeJobId = job.id;
		this.persist();
	}

	saveDraft(value: NyxTrainingJob, editingId: string | null): NyxTrainingJob {
		const job = parseNyxTrainingJob(value);
		const previous = this.config.jobs.find(({ id }) => id === editingId);

		if (job.status !== NyxTrainingJobStatus.DRAFT ||
			(editingId !== null && previous?.status !== NyxTrainingJobStatus.DRAFT))
			throw new Error('Only a saved draft can be updated.');

		if (job.datasetIds.some((id) => !this.config.datasets.some((item) => item.id === id)))
			throw new Error('Resolve missing datasets before saving.');

		const draft = previous ? { ...job, id: previous.id, createdAt: previous.createdAt } : job;
		const jobs = previous
			? this.config.jobs.map((item) => item.id === previous.id ? draft : item)
			: [...this.config.jobs, draft];
		const next = parseNyxTrainingConfig({ ...this.config, jobs, activeJobId: draft.id }, true);

		this.commitDraftConfig(next);
		return draft;
	}

	// Publish only after the single storage write succeeds. Never roll back by deleting the key.
	private commitDraftConfig(next: NyxTrainingConfig): void {
		if (!browser) throw new Error('Browser storage is unavailable.');
		localStorage.setItem(NYX_TRAINING_LOCALSTORAGE_KEY, JSON.stringify(next));
		this.config = next;
	}

	initialize(): void {
		if (this.initialized || !browser) return;

		try {
			const stored = localStorage.getItem(NYX_TRAINING_LOCALSTORAGE_KEY);

			if (stored) this.config = parseNyxTrainingConfig(JSON.parse(stored), true);
		} catch (error) {
			console.error('Failed to load NYX training configuration:', error);
			this.config = createDefaultNyxTrainingConfig();
		}

		this.initialized = true;
	}

	removeDataset(id: string): void {
		if (this.config.jobs.some(({ datasetIds }) => datasetIds.includes(id)))
			throw new Error('Remove jobs that reference this dataset first.');

		this.config.datasets = this.config.datasets.filter((dataset) => dataset.id !== id);
		this.persist();
	}

	removeJob(id: string): void {
		this.config.jobs = this.config.jobs.filter((job) => job.id !== id);

		if (this.config.activeJobId === id) this.config.activeJobId = null;

		this.persist();
	}

	replaceConfig(value: NyxTrainingConfig): void {
		this.commitDraftConfig(parseNyxTrainingConfig(value, true));
	}

	selectJob(id: string | null): void {
		if (id !== null && !this.config.jobs.some((job) => job.id === id)) return;

		this.config.activeJobId = id;
		this.persist();
	}

	updateJob(id: string, value: Partial<NyxTrainingJob>): void {
		const index = this.config.jobs.findIndex((job) => job.id === id);

		if (index < 0) return;

		this.config.jobs[index] = parseNyxTrainingJob({ ...this.config.jobs[index], ...value });
		this.persist();
	}

	private persist(): void {
		if (!browser) return;

		try {
			localStorage.setItem(NYX_TRAINING_LOCALSTORAGE_KEY, JSON.stringify(this.config));
		} catch (error) {
			console.error('Failed to persist NYX training configuration:', error);
		}
	}
}

export const nyxTrainingStore = new NyxTrainingStore();
