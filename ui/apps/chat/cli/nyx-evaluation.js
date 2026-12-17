import { spawn } from 'node:child_process';
import { dirname } from 'node:path';

const LOG_LIMIT = 500;
const REPORT_LIMIT = 2 * 1024 * 1024;

/** @typedef {{ error: string | null, exitCode: number | null, finishedAt: string | null, logs: Array<{ line: string, source: string }>, processId: number | null, report: Record<string, unknown> | null, startedAt: string | null, status: string }} EvaluationState */

export function createNyxEvaluationManager(
	/** @type {{ evaluator: string, python: string }} */ { evaluator, python }
) {
	/** @type {import('node:child_process').ChildProcess | null} */
	let child = null;
	let cancelled = false;
	let stdout = '';
	/** @type {EvaluationState} */
	let state = {
		error: null,
		exitCode: null,
		finishedAt: null,
		logs: [],
		processId: null,
		report: null,
		startedAt: null,
		status: 'idle'
	};

	function append(/** @type {string} */ source, /** @type {Buffer | string} */ chunk) {
		const text = String(chunk);

		if (source === 'stdout') {
			if (stdout.length + text.length > REPORT_LIMIT) {
				state.error = 'Evaluation output exceeded 2 MiB.';
				child?.kill();
				return;
			}
			stdout += text;
		}

		for (const line of text.split(/\r?\n/)) {
			if (line) state.logs.push({ line, source });
		}
		if (state.logs.length > LOG_LIMIT) state.logs.splice(0, state.logs.length - LOG_LIMIT);
	}

	function status() {
		return structuredClone(state);
	}

	function start() {
		if (child) throw new Error('An evaluation process is already running.');

		cancelled = false;
		stdout = '';
		state = {
			error: null,
			exitCode: null,
			finishedAt: null,
			logs: [],
			processId: null,
			report: null,
			startedAt: new Date().toISOString(),
			status: 'running'
		};

		const process = spawn(python, [evaluator, '--evaluate'], {
			cwd: dirname(evaluator),
			stdio: ['ignore', 'pipe', 'pipe'],
			windowsHide: true
		});
		child = process;
		state.processId = process.pid ?? null;
		process.stdout?.on('data', (chunk) => append('stdout', chunk));
		process.stderr?.on('data', (chunk) => append('stderr', chunk));
		process.on('error', (error) => (state.error = error.message));
		process.on('close', (code, signal) => {
			state.exitCode = code;
			state.finishedAt = new Date().toISOString();
			state.processId = null;

			if (!cancelled && !state.error) {
				try {
					const report = JSON.parse(stdout);
					if (!report || typeof report !== 'object' || Array.isArray(report))
						throw new Error('Evaluator returned an invalid report.');
					state.report = report;
				} catch (error) {
					state.error =
						error instanceof Error ? error.message : 'Unable to parse evaluation report.';
				}
			}

			state.status = cancelled
				? 'cancelled'
				: state.report && (code === 0 || code === 1)
					? 'completed'
					: 'failed';
			if (state.status === 'failed' && !state.error)
				state.error = `Evaluator exited with code ${code ?? 'unknown'}${signal ? ` (${signal})` : ''}.`;
			child = null;
		});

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
