import type {
	NyxDatasetFormat,
	NyxTrainingJobStatus,
	NyxTrainingResourceStatus
} from '#lib/enums/index.ts';

export interface NyxTrainingDataset {
	createdAt: string;
	description: string;
	format: NyxDatasetFormat;
	id: string;
	name: string;
	path: string;
	recordCount: number | null;
	status: NyxTrainingResourceStatus;
	updatedAt: string;
}

export interface NyxTrainingHyperparameters {
	allowGeneratedSplit: boolean;
	batchSize: number;
	epochs: number;
	learningRate: number;
	maxSteps: number;
	seed: number;
	splitGroup?: 'group' | 'record';
	splitSeed: number;
	validationSplit: number;
	warmupRatio: number;
	weightDecay: number;
}

export interface NyxTrainingDiagnostic {
	code: string;
	detail: Record<string, unknown>;
	message: string;
	severity: 'info' | 'warning';
}

export interface NyxTrainingPartitionSummary {
	kind: 'evaluation' | 'quarantine' | 'train';
	negative: number;
	positive: number;
	tasks: number;
}

export interface NyxTrainingEvaluationSummary {
	partitions: Record<string, { status: 'evaluated' | 'not_evaluated'; tasks: number }>;
	reason: string | null;
	status: 'evaluated' | 'not_evaluated' | 'partially_evaluated';
}

export interface NyxTrainingUnscorableExample {
	missing_required: string[];
	partition: string;
	reason: string | null;
	task_id: string;
}

export interface NyxTrainingDatasetSummary {
	diagnostics: NyxTrainingDiagnostic[];
	evaluation: NyxTrainingEvaluationSummary;
	partitions: Record<string, NyxTrainingPartitionSummary>;
	sources: Array<Record<string, unknown>>;
	unscorable?: {
		examples: NyxTrainingUnscorableExample[];
		total: number;
	};
}

export interface NyxTrainingJob {
	baseCheckpointId: string | null;
	createdAt: string;
	datasetIds: string[];
	finishedAt: string | null;
	hyperparameters: NyxTrainingHyperparameters;
	id: string;
	metrics: Record<string, number>;
	name: string;
	outputCheckpointId: string | null;
	outputPath: string;
	startedAt: string | null;
	status: NyxTrainingJobStatus;
	updatedAt: string;
}

export interface NyxTrainingConfig {
	activeJobId: string | null;
	datasets: NyxTrainingDataset[];
	jobs: NyxTrainingJob[];
	schema: 'nyx.training.v1';
}

export interface NyxTrainingRuntimeState {
	checkpoint: string | null;
	dataset: NyxTrainingDatasetSummary | null;
	diagnostics: NyxTrainingDiagnostic[];
	elapsedSeconds: number;
	error: string | null;
	finishedAt: string | null;
	jobId: string | null;
	logs: Array<{ at: string; line: string; source: 'stderr' | 'stdout' }>;
	metrics: Record<string, unknown>;
	processId: number | null;
	progress: {
		epoch: number;
		epochs: number;
		loss: number | null;
		step: number;
		steps: number;
	};
	splits: string[];
	startedAt: string | null;
	status: 'cancelled' | 'cancelling' | 'completed' | 'failed' | 'idle' | 'running';
	telemetry: Record<string, number>;
}
