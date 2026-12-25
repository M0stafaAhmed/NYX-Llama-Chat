import { spawn } from 'node:child_process';
import { freemem, totalmem } from 'node:os';
import { dirname, isAbsolute, relative, resolve } from 'node:path';

const LOG_LIMIT = 1000;

/** @typedef {{ allowGeneratedSplit: boolean, batchSize: number, epochs: number, learningRate: number, maxSteps: number, seed: number, splitGroup?: 'group' | 'record', splitSeed: number, validationSplit: number, warmupRatio: number, weightDecay: number }} TrainingHyperparameters */
/** @typedef {{ baseCheckpointPath: string, datasetPaths: string[], hyperparameters: TrainingHyperparameters, jobId: string, outputDirectory: string }} TrainingRequest */
/** @typedef {{ checkpoint: string | null, dataset: Record<string, any> | null, diagnostics: Array<Record<string, any>>, elapsedSeconds: number, error: string | null, finishedAt: string | null, jobId: string | null, logs: Array<{ at: string, line: string, source: string }>, metrics: Record<string, unknown>, processId: number | null, progress: { epoch: number, epochs: number, loss: number | null, step: number, steps: number }, splits: string[], startedAt: string | null, status: string, telemetry: Record<string, number> }} TrainingState */

function inside(/** @type {string} */ parent, /** @type {string} */ child) {
	const path = relative(parent, child);

	return path === '' || (!path.startsWith('..') && !isAbsolute(path));
}

function requirePath(/** @type {unknown} */ value, /** @type {string} */ name) {
	if (typeof value !== 'string' || !value.trim() || !isAbsolute(value.trim()))
		throw new Error(`${name} must be an absolute path.`);

	return resolve(value.trim());
}

function number(
	/** @type {unknown} */ value,
	/** @type {string} */ name,
	/** @type {number} */ minimum,
	/** @type {number} */ maximum,
	integer = false
) {
	if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum)
		throw new Error(`Invalid ${name}.`);

	if (integer && !Number.isInteger(value)) throw new Error(`${name} must be an integer.`);

	return value;
}

export function validateTrainingRequest(/** @type {any} */ value) {
	if (!value || typeof value !== 'object' || Array.isArray(value))
		throw new Error('Invalid training request.');

	const baseCheckpointPath = requirePath(value.baseCheckpointPath, 'Base checkpoint');
	const outputDirectory = requirePath(value.outputDirectory, 'Output directory');

	if (inside(baseCheckpointPath, outputDirectory))
		throw new Error('Output directory cannot be the base checkpoint or inside it.');

	if (
		!Array.isArray(value.datasetPaths) ||
		value.datasetPaths.length < 1 ||
		value.datasetPaths.length > 8
	)
		throw new Error('Select between one and eight dataset bundles.');

	const datasetPaths = value.datasetPaths.map((/** @type {unknown} */ path) =>
		requirePath(path, 'Dataset bundle')
	);
	const hyperparameters = value.hyperparameters;

	if (!hyperparameters || typeof hyperparameters !== 'object' || Array.isArray(hyperparameters))
		throw new Error('Training hyperparameters are required.');

	return {
		baseCheckpointPath,
		datasetPaths,
		hyperparameters: {
			allowGeneratedSplit: hyperparameters.allowGeneratedSplit === true,
			batchSize: number(hyperparameters.batchSize, 'batch size', 1, 4096, true),
			epochs: number(hyperparameters.epochs, 'epochs', 1, 10000, true),
			learningRate: number(hyperparameters.learningRate, 'learning rate', Number.MIN_VALUE, 1),
			maxSteps: number(hyperparameters.maxSteps, 'maximum steps', 0, 1_000_000_000, true),
			seed: number(hyperparameters.seed, 'seed', 0, 2_147_483_647, true),
			splitGroup: hyperparameters.splitGroup === 'record' ? 'record' : 'group',
			splitSeed: number(
				hyperparameters.splitSeed ?? hyperparameters.seed,
				'split seed',
				0,
				2_147_483_647,
				true
			),
			validationSplit: number(hyperparameters.validationSplit ?? 0, 'validation split', 0, 0.5),
			warmupRatio: number(hyperparameters.warmupRatio, 'warmup ratio', 0, 1),
			weightDecay: number(hyperparameters.weightDecay, 'weight decay', 0, 1)
		},
		jobId:
			typeof value.jobId === 'string' && value.jobId.trim()
				? value.jobId.trim().slice(0, 80)
				: crypto.randomUUID(),
		outputDirectory
	};
}

function argsFor(
	/** @type {string} */ trainer,
	/** @type {string | undefined} */ methodsFile,
	/** @type {TrainingRequest} */ request
) {
	const h = request.hyperparameters;
	const args = [
		trainer,
		'--model',
		request.baseCheckpointPath,
		'--output',
		request.outputDirectory,
		'--epochs',
		String(h.epochs),
		'--batch-size',
		String(h.batchSize),
		'--learning-rate',
		String(h.learningRate),
		'--max-steps',
		String(h.maxSteps),
		'--seed',
		String(h.seed),
		'--warmup-ratio',
		String(h.warmupRatio),
		'--weight-decay',
		String(h.weightDecay)
	];
	if (methodsFile) args.push('--methods-file', methodsFile);

	// A JSONL dataset without its own split is refused by the trainer unless the
	// run authorises a seeded one; the seed is always sent so a rerun reproduces it.
	args.push('--split-seed', String(h.splitSeed));

	// Only generate a split when explicitly authorised by allowGeneratedSplit.
	if (h.allowGeneratedSplit) {
		args.push('--split-generate');
		args.push('--split-ratio', String(h.validationSplit > 0 ? h.validationSplit : 0.1));
		if (h.splitGroup === 'record') {
			args.push('--split-group', 'record');
		}
	}

	for (const path of request.datasetPaths) args.push('--data', path);

	return args;
}

function previewArgs(
	/** @type {string} */ trainer,
	/** @type {string | undefined} */ methodsFile,
	/** @type {TrainingRequest} */ request
) {
	return [...argsFor(trainer, methodsFile, request), '--check-only', '--split-dry-run'];
}

/** @returns {TrainingState} */
function publicState(/** @type {TrainingState} */ state) {
	return {
		...state,
		dataset: state.dataset ?? null,
		diagnostics: state.diagnostics ?? [],
		processId: state.processId ?? null,
		splits: state.splits ?? [],
		telemetry: {
			...state.telemetry,
			ramFreeBytes: freemem(),
			ramTotalBytes: totalmem()
		}
	};
}

export function createNyxTrainingManager(
	/** @type {{ methodsFile?: string, python: string, trainer: string }} */ {
		methodsFile,
		python,
		trainer
	}
) {
	/** @type {import('node:child_process').ChildProcess | null} */
	let child = null;
	let cancelled = false;
	/** @type {TrainingState} */
	let state = {
		checkpoint: null,
		dataset: null,
		diagnostics: [],
		elapsedSeconds: 0,
		error: null,
		finishedAt: null,
		jobId: null,
		logs: [],
		metrics: {},
		processId: null,
		progress: { epoch: 0, epochs: 0, loss: null, step: 0, steps: 0 },
		splits: [],
		startedAt: null,
		status: 'idle',
		telemetry: {}
	};

	function append(/** @type {string} */ source, /** @type {Buffer | string} */ chunk) {
		for (const line of String(chunk).split(/\r?\n/)) {
			if (!line) continue;

			state.logs.push({ at: new Date().toISOString(), line, source });

			if (state.logs.length > LOG_LIMIT) state.logs.splice(0, state.logs.length - LOG_LIMIT);

			if (line.startsWith('NYX_EVENT ')) {
				try {
					const event = JSON.parse(line.slice(10));

					if (event.type === 'progress') state.progress = { ...state.progress, ...event };

					if (event.type === 'metrics') state.metrics = { ...state.metrics, ...event.metrics };

					if (event.type === 'telemetry')
						state.telemetry = { ...state.telemetry, ...event.telemetry };

					if (event.type === 'checkpoint' && typeof event.path === 'string')
						state.checkpoint = event.path;

					if (event.type === 'dataset' && event.dataset) state.dataset = event.dataset;

					if (event.type === 'diagnostics' && Array.isArray(event.diagnostics))
						state.diagnostics = event.diagnostics;

					if (event.type === 'split' && Array.isArray(event.paths)) state.splits = event.paths;
				} catch {
					// Keep malformed event lines visible as ordinary trainer output.
				}
			}
		}
	}

	function status() {
		if (state.startedAt && ['running', 'cancelling'].includes(state.status))
			state.elapsedSeconds = (Date.now() - Date.parse(state.startedAt)) / 1000;

		return publicState(state);
	}

	function start(/** @type {unknown} */ value) {
		if (child) throw new Error('A training process is already running.');

		const request = validateTrainingRequest(value);

		cancelled = false;
		state = {
			checkpoint: null,
			dataset: null,
			diagnostics: [],
			elapsedSeconds: 0,
			error: null,
			finishedAt: null,
			jobId: request.jobId,
			logs: [],
			metrics: {},
			processId: null,
			progress: { epoch: 0, epochs: request.hyperparameters.epochs, loss: null, step: 0, steps: 0 },
			splits: [],
			startedAt: new Date().toISOString(),
			status: 'running',
			telemetry: {}
		};

		const process = spawn(python, argsFor(trainer, methodsFile, request), {
			cwd: dirname(trainer),
			stdio: ['ignore', 'pipe', 'pipe'],
			windowsHide: true
		});

		child = process;
		state.processId = process.pid ?? null;
		process.stdout?.on('data', (chunk) => append('stdout', chunk));
		process.stderr?.on('data', (chunk) => append('stderr', chunk));
		process.on('error', (error) => {
			state.error = error.message;
		});
		process.on('close', (code, signal) => {
			state.finishedAt = new Date().toISOString();
			state.elapsedSeconds =
				(Date.parse(state.finishedAt) - Date.parse(state.startedAt ?? state.finishedAt)) / 1000;
			state.processId = null;
			state.status = cancelled
				? 'cancelled'
				: code === 0 && state.checkpoint
					? 'completed'
					: 'failed';

			if (state.status === 'failed' && !state.error)
				state.error = `Trainer exited with code ${code ?? 'unknown'}${signal ? ` (${signal})` : ''}.`;

			child = null;
		});

		return status();
	}

	/**
	 * Read the dataset summary a run would use, without training and without
	 * writing anything. The panel shows the holdout numbers before training.
	 * @param {unknown} value
	 * @returns {Promise<{ dataset: Record<string, any> | null, error: string | null, ok: boolean }>}
	 */
	function preview(value) {
		let request;

		try {
			request = validateTrainingRequest(value);
		} catch (error) {
			return Promise.resolve({
				dataset: null,
				error: error instanceof Error ? error.message : String(error),
				ok: false
			});
		}

		return new Promise((resolve) => {
			const process = spawn(python, previewArgs(trainer, methodsFile, request), {
				cwd: dirname(trainer),
				stdio: ['ignore', 'pipe', 'pipe'],
				windowsHide: true
			});
			let output = '';
			let failure = '';

			process.stdout?.on('data', (chunk) => (output += String(chunk)));
			process.stderr?.on('data', (chunk) => (failure += String(chunk)));
			process.on('error', (error) => resolve({ dataset: null, error: error.message, ok: false }));
			process.on('close', (code) => {
				let dataset = null;

				for (const line of output.split(/\r?\n/)) {
					if (!line.startsWith('NYX_EVENT ')) continue;

					try {
						const event = JSON.parse(line.slice(10));

						if (event.type === 'dataset' && event.dataset) dataset = event.dataset;
					} catch {
						// Keep an unparsable event visible as ordinary output below.
					}
				}

				const message = [failure, output].filter(Boolean).join('\n').trim();
				resolve({
					dataset,
					error: code === 0 && dataset ? null : message.split(/\r?\n/).slice(-4).join('\n'),
					ok: code === 0 && Boolean(dataset)
				});
			});
		});
	}

	function cancel() {
		if (!child) throw new Error('No training process is running.');

		cancelled = true;
		state.status = 'cancelling';

		if (process.platform === 'win32' && child.pid) {
			spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], {
				stdio: 'ignore',
				windowsHide: true
			}).on('error', () => child?.kill());
		} else {
			child.kill('SIGTERM');
		}

		return status();
	}

	return { cancel, preview, start, status };
}
