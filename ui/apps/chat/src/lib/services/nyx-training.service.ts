import type { NyxTrainingHyperparameters, NyxTrainingRuntimeState } from '#lib/types/index.ts';

const ROOT = '/nyx/api/training';

async function request(path: string, init?: RequestInit): Promise<NyxTrainingRuntimeState> {
	const response = await fetch(`${ROOT}/${path}`, init);
	const value: unknown = await response.json();

	if (!response.ok) {
		const message =
			value && typeof value === 'object' && 'error' in value && typeof value.error === 'string'
				? value.error
				: `Training bridge returned HTTP ${response.status}.`;

		throw new Error(message);
	}

	return value as NyxTrainingRuntimeState;
}

export function cancelNyxTraining(): Promise<NyxTrainingRuntimeState> {
	return request('cancel', { method: 'POST' });
}

export function getNyxTrainingStatus(): Promise<NyxTrainingRuntimeState> {
	return request('status');
}

export interface NyxTrainingPreview {
	dataset: NyxTrainingRuntimeState['dataset'];
	error: string | null;
	ok: boolean;
}

export async function previewNyxTraining(value: {
	baseCheckpointPath: string;
	datasetPaths: string[];
	hyperparameters: NyxTrainingHyperparameters;
	jobId: string;
	outputDirectory: string;
}): Promise<NyxTrainingPreview> {
	const response = await fetch(`${ROOT}/preview`, {
		body: JSON.stringify(value),
		headers: { 'Content-Type': 'application/json' },
		method: 'POST'
	});
	const payload: unknown = await response.json();

	if (!response.ok)
		throw new Error(
			payload && typeof payload === 'object' && 'error' in payload && typeof payload.error === 'string'
				? payload.error
				: `Training bridge returned HTTP ${response.status}.`
		);

	return payload as NyxTrainingPreview;
}

export function startNyxTraining(value: {
	baseCheckpointPath: string;
	datasetPaths: string[];
	hyperparameters: NyxTrainingHyperparameters;
	jobId: string;
	outputDirectory: string;
}): Promise<NyxTrainingRuntimeState> {
	return request('start', {
		body: JSON.stringify(value),
		headers: { 'Content-Type': 'application/json' },
		method: 'POST'
	});
}
