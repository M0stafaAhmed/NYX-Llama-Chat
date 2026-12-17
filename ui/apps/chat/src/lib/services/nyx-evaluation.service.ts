export type NyxEvaluationRuntime = {
	error: string | null;
	exitCode: number | null;
	finishedAt: string | null;
	logs: Array<{ line: string; source: string }>;
	processId: number | null;
	report: Record<string, unknown> | null;
	startedAt: string | null;
	status: 'cancelled' | 'cancelling' | 'completed' | 'failed' | 'idle' | 'running';
};

async function request(path: string, method = 'GET'): Promise<NyxEvaluationRuntime> {
	const response = await fetch(`/nyx/api/evaluation/${path}`, { method });
	const value = await response.json();

	if (!response.ok)
		throw new Error(value.error ?? `Evaluation bridge returned HTTP ${response.status}.`);
	return value as NyxEvaluationRuntime;
}

export const getNyxEvaluationStatus = () => request('status');
export const startNyxEvaluation = () => request('start', 'POST');
export const cancelNyxEvaluation = () => request('cancel', 'POST');
