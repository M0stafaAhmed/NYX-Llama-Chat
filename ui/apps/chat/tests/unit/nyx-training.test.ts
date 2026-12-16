import { NYX_TRAINING_SCHEMA } from '#lib/constants/index.ts';
import {
	NyxDatasetFormat,
	NyxTrainingJobStatus,
	NyxTrainingResourceStatus
} from '#lib/enums/index.ts';
import {
	createDefaultNyxTrainingConfig,
	createDefaultNyxTrainingHyperparameters,
	createNyxTrainingDatasetTemplate,
	parseNyxTrainingConfig,
	parseNyxTrainingDataset,
	parseNyxTrainingHyperparameters,
	parseNyxTrainingJob
} from '#lib/utils/nyx-training.ts';
import { describe, expect, it } from 'vitest';

const timestamp = '2026-12-16T21:00:00.000Z';

function dataset(id = 'dataset-1') {
	return {
		createdAt: timestamp,
		description: 'Decision routing examples',
		format: NyxDatasetFormat.JSONL,
		id,
		name: 'NYX routing dataset',
		path: 'D:\\NYX\\datasets\\routing.jsonl',
		recordCount: 1200,
		status: NyxTrainingResourceStatus.CONFIGURED,
		updatedAt: timestamp
	};
}

function job(id = 'job-1') {
	return {
		baseCheckpointId: 'decision-1',
		createdAt: timestamp,
		datasetIds: ['dataset-1'],
		finishedAt: null,
		hyperparameters: createDefaultNyxTrainingHyperparameters(),
		id,
		metrics: {},
		name: 'Router fine-tune',
		outputCheckpointId: null,
		outputPath: 'D:\\NYX\\decision\\runs\\router-1',
		startedAt: null,
		status: NyxTrainingJobStatus.DRAFT,
		updatedAt: timestamp
	};
}

function config() {
	return {
		activeJobId: 'job-1',
		datasets: [dataset()],
		jobs: [job()],
		schema: NYX_TRAINING_SCHEMA
	};
}

describe('NYX training laboratory configuration', () => {
	it('starts without claiming a trainer or job exists', () => {
		const value = createDefaultNyxTrainingConfig();

		expect(value.schema).toBe(NYX_TRAINING_SCHEMA);
		expect(value.activeJobId).toBeNull();
		expect(value.datasets).toEqual([]);
		expect(value.jobs).toEqual([]);
	});

	it('parses dataset evidence without validating the filesystem path', () => {
		const value = parseNyxTrainingDataset(dataset());

		expect(value.recordCount).toBe(1200);
		expect(value.status).toBe(NyxTrainingResourceStatus.CONFIGURED);
	});

	it('parses a draft job without inventing lifecycle timestamps', () => {
		const value = parseNyxTrainingJob(job());

		expect(value.status).toBe(NyxTrainingJobStatus.DRAFT);
		expect(value.startedAt).toBeNull();
		expect(value.finishedAt).toBeNull();
	});

	it.each([
		['epochs', 0, 'Epochs must be an integer between 1 and 10000.'],
		['learningRate', 0, 'Learning rate must be greater than 0 and at most 1.'],
		['validationSplit', 0.75, 'Validation split must be between 0 and 0.5.']
	])('rejects invalid %s', (field, value, message) => {
		expect(() =>
			parseNyxTrainingHyperparameters({
				...createDefaultNyxTrainingHyperparameters(),
				[field]: value
			})
		).toThrow(message);
	});

	it('rejects duplicate dataset ids', () => {
		expect(() => parseNyxTrainingConfig({ ...config(), datasets: [dataset(), dataset()] })).toThrow(
			'Training dataset ids must be unique.'
		);
	});

	it('rejects jobs that reference an unknown dataset', () => {
		expect(() =>
			parseNyxTrainingConfig({ ...config(), jobs: [{ ...job(), datasetIds: ['missing'] }] })
		).toThrow('Training job job-1 references an unknown dataset.');
	});

	it('rejects a training job without a dataset', () => {
		expect(() => parseNyxTrainingJob({ ...job(), datasetIds: [] })).toThrow(
			'Training jobs require at least one dataset.'
		);
	});

	it('clears an absent active job reference', () => {
		const value = parseNyxTrainingConfig({ ...config(), activeJobId: 'missing' });

		expect(value.activeJobId).toBeNull();
	});

	it('preserves a manifest through a JSON round trip', () => {
		const first = parseNyxTrainingConfig(config());
		const second = parseNyxTrainingConfig(JSON.parse(JSON.stringify(first)));

		expect(second).toEqual(first);
	});

	it('rejects unknown schemas', () => {
		expect(() => parseNyxTrainingConfig({ ...config(), schema: 'nyx.training.v2' })).toThrow(
			`Unsupported training schema. Expected ${NYX_TRAINING_SCHEMA}.`
		);
	});

	it('downloads a valid two-row JSONL dataset template', () => {
		const rows = createNyxTrainingDatasetTemplate()
			.trim()
			.split('\n')
			.map((line) => JSON.parse(line));

		expect(rows).toHaveLength(2);
		expect(rows[0].schema).toBe('nyx.training.example.v1');
		expect(rows[0].required_method_ids).toEqual(['SUB-009-04']);
		expect(rows[1].abstain).toBe(true);
	});
});
