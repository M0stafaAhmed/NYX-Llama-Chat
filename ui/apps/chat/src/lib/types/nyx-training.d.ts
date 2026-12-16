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
	batchSize: number;
	epochs: number;
	learningRate: number;
	maxSteps: number;
	seed: number;
	validationSplit: number;
	warmupRatio: number;
	weightDecay: number;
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
	startedAt: string | null;
	status: 'cancelled' | 'cancelling' | 'completed' | 'failed' | 'idle' | 'running';
	telemetry: Record<string, number>;
}
