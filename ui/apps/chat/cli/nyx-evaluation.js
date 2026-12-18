import { spawn } from 'node:child_process';
import { isAbsolute, resolve } from 'node:path';

const LOG_LIMIT = 500;
const REPORT_LIMIT = 2 * 1024 * 1024;

function checkpoint(/** @type {unknown} */ value, /** @type {string} */ name) {
	if (typeof value !== 'string' || !value.trim() || !isAbsolute(value.trim()))
		throw new Error(`${name} checkpoint must be an absolute path.`);
	return resolve(value.trim());
}

function cases(/** @type {any} */ report) {
	return Array.isArray(report?.cases) ? report.cases : [];
}

function passed(/** @type {any} */ report) {
	return Array.isArray(report?.cases)
		? report.cases.filter((/** @type {any} */ item) => item?.relevance_check === 'PASS').length
		: 0;
}

function comparison(
	/** @type {string} */ baselinePath,
	/** @type {string} */ candidatePath,
	/** @type {any} */ baseline,
	/** @type {any} */ candidate
) {
	const baselineCases = new Map(
		(baseline.cases ?? []).map((/** @type {any} */ item) => [item.case, item])
	);
	const candidateCases = new Map(
		(candidate.cases ?? []).map((/** @type {any} */ item) => [item.case, item])
	);
	const names = [...new Set([...baselineCases.keys(), ...candidateCases.keys()])];
	const improved = names.filter(
		(name) =>
			baselineCases.get(name)?.relevance_check !== 'PASS' &&
			candidateCases.get(name)?.relevance_check === 'PASS'
	);
	const regressed = names.filter(
		(name) =>
			baselineCases.get(name)?.relevance_check === 'PASS' &&
			candidateCases.get(name)?.relevance_check !== 'PASS'
	);
	const measured = cases(candidate).length > 0;
	const evaluation = {
		candidate_tasks: cases(candidate).length,
		baseline_tasks: cases(baseline).length,
		status: measured ? 'evaluated' : 'not_evaluated',
		training_evaluation: candidate?.contract?.training_evaluation ?? null,
		baseline_training_evaluation: baseline?.contract?.training_evaluation ?? null
	};

	return {
		baseline,
		baseline_checkpoint: baselinePath,
		candidate,
		candidate_checkpoint: candidatePath,
		contract: candidate?.contract ?? null,
		delta: {
			improved_cases: improved,
			regressed_cases: regressed,
			relevance_passed: passed(candidate) - passed(baseline)
		},
		diagnostics: candidate?.contract?.diagnostics ?? [],
		evaluation,
		quality_status: measured ? (candidate.quality_status ?? 'NOT_EVALUATED') : 'NOT_EVALUATED',
		schema: 'nyx.cognitive.comparison.v1',
		// An evaluation that scored no task is not a pass, whatever the evaluator returned.
		status: !measured
			? 'NOT_EVALUATED'
			: candidate.status === 'PASS' && regressed.length === 0
				? 'PASS'
				: 'FAIL'
	};
}

export function createNyxEvaluationManager(
	/** @type {{ evaluator: string, python: string, root: string, runner: string }} */ {
		evaluator,
		python,
		root,
		runner
	}
) {
	/** @type {import('node:child_process').ChildProcess | null} */
	let child = null;
	let cancelled = false;
	let output = '';
	/** @type {any} */
	let request = null;
	/** @type {any} */
	let baseline = null;
	/** @type {string | null} */
	let stage = null;
	/** @type {any} */
	let state = {
		baselineCheckpoint: null,
		candidateCheckpoint: null,
		error: null,
		finishedAt: null,
		logs: [],
		processId: null,
		report: null,
		stage: null,
		startedAt: null,
		status: 'idle'
	};

	function append(/** @type {string} */ source, /** @type {Buffer | string} */ chunk) {
		const text = String(chunk);
		if (source === 'stdout') {
			if (output.length + text.length > REPORT_LIMIT) {
				state.error = 'Evaluation output exceeded 2 MiB.';
				child?.kill();
				return;
			}
			output += text;
		}
		for (const line of text.split(/\r?\n/)) if (line) state.logs.push({ line, source, stage });
		if (state.logs.length > LOG_LIMIT) state.logs.splice(0, state.logs.length - LOG_LIMIT);
	}

	function status() {
		return structuredClone(state);
	}

	function fail(/** @type {string} */ message) {
		state.error = message;
		state.finishedAt = new Date().toISOString();
		state.processId = null;
		state.status = cancelled ? 'cancelled' : 'failed';
		child = null;
	}

	function launch(/** @type {string} */ nextStage, /** @type {string} */ path) {
		stage = nextStage;
		state.stage = nextStage;
		output = '';
		const process = spawn(
			python,
			[
				runner,
				'--evaluator',
				evaluator,
				'--root',
				root,
				'--checkpoint',
				path,
				'--threads',
				String(request.threads)
			],
			{ stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true }
		);
		child = process;
		state.processId = process.pid ?? null;
		process.stdout?.on('data', (chunk) => append('stdout', chunk));
		process.stderr?.on('data', (chunk) => append('stderr', chunk));
		process.on('error', (error) => fail(error.message));
		process.on('close', (code, signal) => {
			if (cancelled) return fail('Evaluation cancelled.');
			let report;
			try {
				report = JSON.parse(output);
				if (!report || typeof report !== 'object' || Array.isArray(report))
					throw new Error('Evaluator returned an invalid report.');
			} catch (error) {
				return fail(error instanceof Error ? error.message : 'Unable to parse evaluation report.');
			}
			if (![0, 1].includes(code ?? -1) || report.status === 'ERROR')
				return fail(
					report.message ??
						`Evaluator exited with code ${code ?? 'unknown'}${signal ? ` (${signal})` : ''}.`
				);
			if (nextStage === 'baseline') {
				baseline = report;
				launch('candidate', request.candidateCheckpoint);
				return;
			}
			state.report = comparison(
				request.baselineCheckpoint,
				request.candidateCheckpoint,
				baseline,
				report
			);
			state.finishedAt = new Date().toISOString();
			state.processId = null;
			state.stage = 'complete';
			state.status = 'completed';
			child = null;
		});
	}

	function start(/** @type {any} */ value) {
		if (child) throw new Error('An evaluation process is already running.');
		if (!value || typeof value !== 'object') throw new Error('Invalid evaluation request.');
		const baselineCheckpoint = checkpoint(value.baselineCheckpoint, 'Baseline');
		const candidateCheckpoint = checkpoint(value.candidateCheckpoint, 'Candidate');
		if (baselineCheckpoint === candidateCheckpoint)
			throw new Error('Baseline and candidate checkpoints must differ.');
		const threads = Number(value.threads ?? 4);
		if (!Number.isInteger(threads) || threads < 1 || threads > 4)
			throw new Error('Threads must be between 1 and 4.');
		request = { baselineCheckpoint, candidateCheckpoint, threads };
		baseline = null;
		cancelled = false;
		state = {
			baselineCheckpoint,
			candidateCheckpoint,
			error: null,
			finishedAt: null,
			logs: [],
			processId: null,
			report: null,
			stage: 'baseline',
			startedAt: new Date().toISOString(),
			status: 'running'
		};
		launch('baseline', baselineCheckpoint);
		return status();
	}

	function cancel() {
		if (!child) throw new Error('No evaluation process is running.');
		cancelled = true;
		state.status = 'cancelling';
		if (process.platform === 'win32' && child.pid)
			spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], {
				stdio: 'ignore',
				windowsHide: true
			});
		else child.kill('SIGTERM');
		return status();
	}

	return { cancel, start, status };
}
