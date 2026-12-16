import { createNyxTrainingManager, validateTrainingRequest } from '../../cli/nyx-training.js';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

const directories: string[] = [];

function request(root: string) {
	return {
		baseCheckpointPath: join(root, 'checkpoint'),
		datasetPaths: [join(root, 'dataset')],
		hyperparameters: {
			batchSize: 2,
			epochs: 1,
			learningRate: 0.00002,
			maxSteps: 1,
			seed: 42,
			warmupRatio: 0,
			weightDecay: 0.01
		},
		jobId: 'job-1',
		outputDirectory: join(root, 'outputs')
	};
}

afterEach(async () => {
	await Promise.all(
		directories.splice(0).map((path) => rm(path, { force: true, recursive: true }))
	);
});

describe('NYX training bridge', () => {
	it('rejects paths that could overwrite the base checkpoint', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-training-'));

		directories.push(root);
		const value = request(root);

		value.outputDirectory = join(value.baseCheckpointPath, 'candidate');
		expect(() => validateTrainingRequest(value)).toThrow(/cannot be the base checkpoint/);
	});

	it('allows a checkpoint parent as the timestamped output directory', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-training-'));

		directories.push(root);
		const value = request(root);

		value.outputDirectory = join(root, 'checkpoints');
		value.baseCheckpointPath = join(value.outputDirectory, 'inclusive-existing');
		expect(validateTrainingRequest(value).outputDirectory).toBe(value.outputDirectory);
	});

	it('runs a trainer process and records live progress and its checkpoint', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-training-'));

		directories.push(root);
		const trainer = join(root, 'fake-trainer.mjs');
		const checkpoint = join(root, 'outputs', 'inclusive-test');

		await writeFile(
			trainer,
			[
				`console.log('NYX_EVENT ' + JSON.stringify({type:'progress',epoch:1,epochs:1,step:1,steps:1,loss:0.25}));`,
				`console.log('NYX_EVENT ' + JSON.stringify({type:'telemetry',telemetry:{vramFreeMiB:2048}}));`,
				`console.log('NYX_EVENT ' + JSON.stringify({type:'checkpoint',path:${JSON.stringify(checkpoint)}}));`
			].join('\n')
		);

		const manager = createNyxTrainingManager({ python: process.execPath, trainer });

		manager.start(request(root));

		for (let attempt = 0; attempt < 100 && manager.status().status === 'running'; attempt += 1)
			await new Promise((resolve) => setTimeout(resolve, 10));

		const status = manager.status();

		expect(status.status).toBe('completed');
		expect(status.checkpoint).toBe(checkpoint);
		expect(status.progress).toMatchObject({ loss: 0.25, step: 1, steps: 1 });
		expect(status.telemetry.vramFreeMiB).toBe(2048);
		expect(status.logs.some(({ line }) => line.includes('NYX_EVENT'))).toBe(true);
	});
});
