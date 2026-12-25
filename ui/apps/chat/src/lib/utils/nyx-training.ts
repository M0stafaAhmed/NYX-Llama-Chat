import {
	NYX_COGNITIVE_METHOD_ID_MAX_CHARS,
	NYX_RESOURCE_DESCRIPTION_MAX_CHARS,
	NYX_RESOURCE_NAME_MAX_CHARS,
	NYX_RESOURCE_PATH_MAX_CHARS,
	NYX_TRAINING_DATASET_LIMIT,
	NYX_TRAINING_JOB_LIMIT,
	NYX_TRAINING_METRIC_LIMIT,
	NYX_TRAINING_SCHEMA
} from '#lib/constants/index.ts';
import {
	NyxDatasetFormat,
	NyxTrainingJobStatus,
	NyxTrainingResourceStatus
} from '#lib/enums/index.ts';
import type {
	NyxTrainingConfig,
	NyxTrainingDataset,
	NyxTrainingHyperparameters,
	NyxTrainingJob
} from '#lib/types/index.ts';

function record(value: unknown, message: string): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error(message);

	return value as Record<string, unknown>;
}

function text(value: unknown, field: string, limit: number, required = false): string {
	if (typeof value !== 'string' || value.length > limit) throw new Error(`Invalid ${field}.`);

	const parsed = value.trim();

	if (required && !parsed) throw new Error(`${field} is required.`);

	return parsed;
}

function finiteNumber(value: unknown, field: string): number {
	if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`Invalid ${field}.`);

	return value;
}

function integer(value: unknown, field: string, min: number, max: number): number {
	const parsed = finiteNumber(value, field);

	if (!Number.isInteger(parsed) || parsed < min || parsed > max)
		throw new Error(`${field} must be an integer between ${min} and ${max}.`);

	return parsed;
}

function range(value: unknown, field: string, min: number, max: number): number {
	const parsed = finiteNumber(value, field);

	if (parsed < min || parsed > max) throw new Error(`${field} must be between ${min} and ${max}.`);

	return parsed;
}

function timestamp(value: unknown, field: string, nullable = false): string | null {
	if (nullable && value === null) return null;

	const parsed = text(value, field, 40, true);

	if (!Number.isFinite(Date.parse(parsed))) throw new Error(`Invalid ${field}.`);

	return parsed;
}

function parseMetrics(value: unknown): Record<string, number> {
	const metrics = record(value ?? {}, 'Invalid training metrics.');
	const entries = Object.entries(metrics);

	if (entries.length > NYX_TRAINING_METRIC_LIMIT) throw new Error('Too many training metrics.');

	return Object.fromEntries(
		entries.map(([key, metric]) => {
			const parsedKey = text(key, 'training metric name', 80, true);

			return [parsedKey, finiteNumber(metric, `training metric ${parsedKey}`)];
		})
	);
}

export function createDefaultNyxTrainingHyperparameters(): NyxTrainingHyperparameters {
	return {
		allowGeneratedSplit: false,
		batchSize: 8,
		epochs: 3,
		learningRate: 0.00002,
		maxSteps: 0,
		seed: 42,
		splitGroup: 'group',
		splitSeed: 42,
		validationSplit: 0,
		warmupRatio: 0.03,
		weightDecay: 0.01
	};
}

export function createDefaultNyxTrainingConfig(): NyxTrainingConfig {
	return {
		activeJobId: null,
		datasets: [],
		jobs: [],
		schema: NYX_TRAINING_SCHEMA
	};
}

export function createNyxTrainingDatasetTemplate(): string {
	const rows = [
		{
			abstain: false,
			candidate_methods: [
				{ id: 'SUB-009-04', title: 'Debugging Correctness' },
				{ id: 'SUB-009-09', title: 'PowerShell and Windows Automation' }
			],
			context: 'Windows workstation; a local command fails before the cognitive system starts.',
			id: 'example-001',
			notes: 'Replace this example with one observed owner task.',
			optional_method_ids: ['SUB-009-09'],
			request: 'Diagnose the cognitive system boot failure and verify the repair.',
			required_method_ids: ['SUB-009-04'],
			schema: 'nyx.training.example.v1'
		},
		{
			abstain: true,
			candidate_methods: [],
			context: 'No specialist method is needed for a direct factual response.',
			id: 'example-002',
			notes: 'Use abstain when routing adds no value.',
			optional_method_ids: [],
			request: 'Confirm that the saved configuration exists.',
			required_method_ids: [],
			schema: 'nyx.training.example.v1'
		}
	];

	return `${rows.map((row) => JSON.stringify(row)).join('\n')}\n`;
}

export function parseNyxTrainingDataset(value: unknown): NyxTrainingDataset {
	const dataset = record(value, 'Invalid training dataset.');

	if (!Object.values(NyxDatasetFormat).includes(dataset.format as NyxDatasetFormat))
		throw new Error('Invalid training dataset format.');

	if (
		!Object.values(NyxTrainingResourceStatus).includes(dataset.status as NyxTrainingResourceStatus)
	)
		throw new Error('Invalid training dataset status.');

	return {
		createdAt: timestamp(dataset.createdAt, 'dataset creation timestamp') as string,
		description: text(
			dataset.description,
			'dataset description',
			NYX_RESOURCE_DESCRIPTION_MAX_CHARS
		),
		format: dataset.format as NyxDatasetFormat,
		id: text(dataset.id, 'dataset id', NYX_COGNITIVE_METHOD_ID_MAX_CHARS, true),
		name: text(dataset.name, 'dataset name', NYX_RESOURCE_NAME_MAX_CHARS, true),
		path: text(dataset.path, 'dataset path', NYX_RESOURCE_PATH_MAX_CHARS, true),
		recordCount:
			dataset.recordCount === null
				? null
				: integer(dataset.recordCount, 'Dataset record count', 0, 1_000_000_000),
		status: dataset.status as NyxTrainingResourceStatus,
		updatedAt: timestamp(dataset.updatedAt, 'dataset update timestamp') as string
	};
}

export function parseNyxTrainingHyperparameters(value: unknown): NyxTrainingHyperparameters {
	const hyperparameters = record(value, 'Invalid training hyperparameters.');
	const learningRate = finiteNumber(hyperparameters.learningRate, 'learning rate');

	if (learningRate <= 0 || learningRate > 1)
		throw new Error('Learning rate must be greater than 0 and at most 1.');

	return {
		allowGeneratedSplit: hyperparameters.allowGeneratedSplit === true,
		batchSize: integer(hyperparameters.batchSize, 'Batch size', 1, 4096),
		epochs: integer(hyperparameters.epochs, 'Epochs', 1, 10_000),
		learningRate,
		maxSteps: integer(hyperparameters.maxSteps, 'Maximum steps', 0, 1_000_000_000),
		seed: integer(hyperparameters.seed, 'Seed', 0, 2_147_483_647),
		splitGroup: hyperparameters.splitGroup === 'record' ? 'record' : 'group',
		splitSeed: integer(
			hyperparameters.splitSeed ?? hyperparameters.seed,
			'Split seed',
			0,
			2_147_483_647
		),
		validationSplit: range(hyperparameters.validationSplit, 'Validation split', 0, 0.5),
		warmupRatio: range(hyperparameters.warmupRatio, 'Warmup ratio', 0, 1),
		weightDecay: range(hyperparameters.weightDecay, 'Weight decay', 0, 1)
	};
}

export function parseNyxTrainingJob(value: unknown): NyxTrainingJob {
	const job = record(value, 'Invalid training job.');

	if (!Object.values(NyxTrainingJobStatus).includes(job.status as NyxTrainingJobStatus))
		throw new Error('Invalid training job status.');

	if (!Array.isArray(job.datasetIds) || job.datasetIds.length > NYX_TRAINING_DATASET_LIMIT)
		throw new Error('Invalid training job dataset list.');

	const datasetIds = job.datasetIds.map((id) => text(id, 'training job dataset id', 80, true));

	if (!datasetIds.length) throw new Error('Training jobs require at least one dataset.');

	if (new Set(datasetIds).size !== datasetIds.length)
		throw new Error('Training job dataset ids must be unique.');

	return {
		baseCheckpointId:
			job.baseCheckpointId === null
				? null
				: text(job.baseCheckpointId, 'base checkpoint id', 80, true),
		createdAt: timestamp(job.createdAt, 'job creation timestamp') as string,
		datasetIds,
		finishedAt: timestamp(job.finishedAt, 'job finish timestamp', true),
		hyperparameters: parseNyxTrainingHyperparameters(job.hyperparameters),
		id: text(job.id, 'training job id', 80, true),
		metrics: parseMetrics(job.metrics),
		name: text(job.name, 'training job name', NYX_RESOURCE_NAME_MAX_CHARS, true),
		outputCheckpointId:
			job.outputCheckpointId === null
				? null
				: text(job.outputCheckpointId, 'output checkpoint id', 80, true),
		outputPath: text(job.outputPath, 'training output path', NYX_RESOURCE_PATH_MAX_CHARS),
		startedAt: timestamp(job.startedAt, 'job start timestamp', true),
		status: job.status as NyxTrainingJobStatus,
		updatedAt: timestamp(job.updatedAt, 'job update timestamp') as string
	};
}

export function parseNyxTrainingConfig(value: unknown, recoverDrafts = false): NyxTrainingConfig {
	const config = record(value, 'Invalid training configuration.');

	if (config.schema !== NYX_TRAINING_SCHEMA)
		throw new Error(`Unsupported training schema. Expected ${NYX_TRAINING_SCHEMA}.`);

	if (!Array.isArray(config.datasets) || config.datasets.length > NYX_TRAINING_DATASET_LIMIT)
		throw new Error('Invalid training dataset list.');

	if (!Array.isArray(config.jobs) || config.jobs.length > NYX_TRAINING_JOB_LIMIT)
		throw new Error('Invalid training job list.');

	const datasets = config.datasets.map(parseNyxTrainingDataset);
	const jobs = config.jobs.map(parseNyxTrainingJob);

	if (new Set(datasets.map(({ id }) => id)).size !== datasets.length)
		throw new Error('Training dataset ids must be unique.');

	if (new Set(jobs.map(({ id }) => id)).size !== jobs.length)
		throw new Error('Training job ids must be unique.');

	const datasetIds = new Set(datasets.map(({ id }) => id));

	for (const job of jobs) {
		if (recoverDrafts && job.status === NyxTrainingJobStatus.DRAFT) continue;
		if (job.datasetIds.some((id) => !datasetIds.has(id)))
			throw new Error(`Training job ${job.id} references an unknown dataset.`);
	}

	const activeJobId =
		typeof config.activeJobId === 'string' && jobs.some(({ id }) => id === config.activeJobId)
			? config.activeJobId
			: null;

	return { activeJobId, datasets, jobs, schema: NYX_TRAINING_SCHEMA };
}
