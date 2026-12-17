export type NyxEvaluationRuntime = {
	baselineCheckpoint: string | null;
	candidateCheckpoint: string | null;
	error: string | null;
	finishedAt: string | null;
	logs: Array<{ line: string; source: string; stage: string | null }>;
	processId: number | null;
	report: Record<string, unknown> | null;
	stage: string | null;
	startedAt: string | null;
	status: 'cancelled' | 'cancelling' | 'completed' | 'failed' | 'idle' | 'running';
};

async function request(
	path: string,
	method = 'GET',
	body?: unknown
): Promise<NyxEvaluationRuntime> {
	const response = await fetch(`/nyx/api/evaluation/${path}`, {
		body: body === undefined ? undefined : JSON.stringify(body),
		headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
		method
	});
	const value = await response.json();

	if (!response.ok)
		throw new Error(value.error ?? `Evaluation bridge returned HTTP ${response.status}.`);
	return value as NyxEvaluationRuntime;
}

export const getNyxEvaluationStatus = () => request('status');
export const startNyxEvaluation = (value: {
	baselineCheckpoint: string;
	candidateCheckpoint: string;
	threads: number;
}) => request('start', 'POST', value);
export const cancelNyxEvaluation = () => request('cancel', 'POST');
