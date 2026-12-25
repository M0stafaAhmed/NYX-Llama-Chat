import { createNyxEvaluationManager } from '../../cli/nyx-evaluation.js';
import { createNyxTrainingManager, validateTrainingRequest } from '../../cli/nyx-training.js';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

const directories: string[] = [];

function request(root: string, overrides: Record<string, unknown> = {}) {
	return {
		baseCheckpointPath: join(root, 'checkpoint'),
		datasetPaths: [join(root, 'data.jsonl')],
		hyperparameters: {
			batchSize: 2,
			epochs: 1,
			learningRate: 0.00002,
			maxSteps: 1,
			seed: 42,
			warmupRatio: 0,
			weightDecay: 0.01,
			...overrides
		},
		jobId: 'job-1',
		outputDirectory: join(root, 'outputs')
	};
}

async function settle(manager: { status: () => any }) {
	for (let attempt = 0; attempt < 200 && manager.status().status === 'running'; attempt += 1)
		await new Promise((resolve) => setTimeout(resolve, 10));

	return manager.status();
}

afterEach(async () => {
	await Promise.all(
		directories.splice(0).map((path) => rm(path, { force: true, recursive: true }))
	);
});

describe('NYX dataset contract bridge', () => {
	it('sends the split seed always and generation only when chosen', () => {
		const root = '/tmp/nyx-contract';
		const quiet = validateTrainingRequest(request(root));
		const chosen = validateTrainingRequest(request(root, { validationSplit: 0.2, splitSeed: 9 }));

		expect(quiet.hyperparameters.allowGeneratedSplit).toBe(false);
		expect(quiet.hyperparameters.validationSplit).toBe(0);
		expect(quiet.hyperparameters.splitSeed).toBe(42);
		expect(chosen.hyperparameters.validationSplit).toBe(0.2);
		expect(chosen.hyperparameters.splitSeed).toBe(9);
	});

	it('previews the holdout numbers without starting a run', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-preview-'));

		directories.push(root);
		const trainer = join(root, 'fake-trainer.mjs');
		const dataset = {
			evaluation: {
				partitions: {
					holdout: { status: 'evaluated', tasks: 4 }
				},
				reason: null,
				status: 'evaluated'
			},
			partitions: { holdout: { kind: 'evaluation', negative: 3, positive: 4, tasks: 4 } },
			sources: []
		};

		await writeFile(
			trainer,
			[
				`console.log('NYX_EVENT ' + JSON.stringify({type:'dataset',dataset:${JSON.stringify(dataset)}}));`,
				`console.log('EVALUATION_STATUS: evaluated');`
			].join('\n')
		);

		const manager = createNyxTrainingManager({ python: process.execPath, trainer });
		const preview = await manager.preview(request(root, { validationSplit: 0.2 }));

		expect(preview.ok).toBe(true);
		expect(preview.dataset?.evaluation.status).toBe('evaluated');
		expect(preview.dataset?.evaluation.partitions.holdout.tasks).toBe(4);
	});

	it('previews with the non-mutating trainer flags and writes no sidecar', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-preview-args-'));

		directories.push(root);
		const trainer = join(root, 'fake-trainer.mjs');
		const argvFile = join(root, 'argv.json');

		await writeFile(
			trainer,
			[
				`import { writeFileSync } from 'node:fs';`,
				`writeFileSync(${JSON.stringify(argvFile)}, JSON.stringify(process.argv.slice(2)));`,
				`console.log('NYX_EVENT ' + JSON.stringify({ type: 'dataset', dataset: { evaluation: { partitions: {}, status: 'evaluated' }, partitions: {}, sources: [] } }));`
			].join('\n')
		);

		const manager = createNyxTrainingManager({ python: process.execPath, trainer });
		const preview = await manager.preview(
			request(root, { allowGeneratedSplit: true, validationSplit: 0.2 })
		);

		expect(preview.ok).toBe(true);

		const argv = JSON.parse(await readFile(argvFile, 'utf8')) as string[];

		// The preview asks for a generated split, so it must also say "do not write".
		expect(argv).toContain('--split-generate');
		expect(argv).toContain('--check-only');
		expect(argv).toContain('--split-dry-run');
		expect(await readdir(root)).not.toContain('data.jsonl.split.json');
	});

	it('does not pass --split-generate when allowGeneratedSplit is false even if validationSplit > 0', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-no-gen-'));

		directories.push(root);
		const trainer = join(root, 'fake-trainer.mjs');
		const argvFile = join(root, 'argv.json');

		await writeFile(
			trainer,
			[
				`import { writeFileSync } from 'node:fs';`,
				`writeFileSync(${JSON.stringify(argvFile)}, JSON.stringify(process.argv.slice(2)));`,
				`console.log('NYX_EVENT ' + JSON.stringify({ type: 'dataset', dataset: { evaluation: { partitions: {}, status: 'evaluated' }, partitions: {}, sources: [] } }));`
			].join('\n')
		);

		const manager = createNyxTrainingManager({ python: process.execPath, trainer });
		const preview = await manager.preview(
			request(root, { allowGeneratedSplit: false, validationSplit: 0.2 })
		);

		expect(preview.ok).toBe(true);

		const argv = JSON.parse(await readFile(argvFile, 'utf8')) as string[];
		expect(argv).not.toContain('--split-generate');
	});

	it('never reports an evaluation that scored nothing as a pass', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-eval-'));

		directories.push(root);
		const runner = join(root, 'fake-runner.mjs');

		await writeFile(
			runner,
			`console.log(JSON.stringify({ status: 'PASS', cases: [], contract: { diagnostics: [], training_evaluation: { status: 'not_evaluated' } } }));`
		);

		const manager = createNyxEvaluationManager({
			evaluator: join(root, 'cognitive.py'),
			python: process.execPath,
			root,
			runner
		});

		manager.start({
			baselineCheckpoint: join(root, 'checkpoints', 'v03'),
			candidateCheckpoint: join(root, 'checkpoints', 'v04'),
			threads: 1
		});

		const status = await settle(manager);

		expect(status.status).toBe('completed');
		expect(status.report.status).toBe('NOT_EVALUATED');
		expect(status.report.quality_status).toBe('NOT_EVALUATED');
		expect(status.report.evaluation.status).toBe('not_evaluated');
	});

	it('reports a scored comparison as a pass', async () => {
		const root = await mkdtemp(join(tmpdir(), 'nyx-eval-pass-'));

		directories.push(root);
		const runner = join(root, 'fake-runner.mjs');

		await writeFile(
			runner,
			`console.log(JSON.stringify({ status: 'PASS', cases: [{ case: 'c-1', relevance_check: 'PASS' }], contract: { diagnostics: [], training_evaluation: { status: 'not_evaluated' } } }));`
		);

		const manager = createNyxEvaluationManager({
			evaluator: join(root, 'cognitive.py'),
			python: process.execPath,
			root,
			runner
		});

		manager.start({
			baselineCheckpoint: join(root, 'checkpoints', 'v03'),
			candidateCheckpoint: join(root, 'checkpoints', 'v04'),
			threads: 1
		});

		const status = await settle(manager);

		expect(status.report.status).toBe('PASS');
		expect(status.report.evaluation.candidate_tasks).toBe(1);
	});
});
