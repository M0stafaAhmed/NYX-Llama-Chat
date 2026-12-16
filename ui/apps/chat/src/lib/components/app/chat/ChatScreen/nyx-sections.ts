import type { NyxSection } from '#lib/stores/nyx-interface.svelte.ts';
import {
	Activity,
	BrainCircuit,
	Database,
	FlaskConical,
	Gauge,
	Settings2
} from '@lucide/svelte';

export interface NyxSectionDefinition {
	description: string;
	icon: typeof Settings2;
	id: NyxSection;
	phase: number;
	title: string;
}

export const NYX_SECTIONS: NyxSectionDefinition[] = [
	{
		description: 'Profiles, operating prompts and configuration ownership',
		icon: Settings2,
		id: 'foundation',
		phase: 1,
		title: 'Foundation'
	},
	{
		description: 'Models, checkpoints and knowledge sources',
		icon: Database,
		id: 'models',
		phase: 2,
		title: 'Models and knowledge'
	},
	{
		description: 'Decision routing and bounded method selection',
		icon: BrainCircuit,
		id: 'cognition',
		phase: 3,
		title: 'Cognitive engine'
	},
	{
		description: 'Supervised datasets, jobs and hyperparameters',
		icon: FlaskConical,
		id: 'training',
		phase: 4,
		title: 'Training laboratory'
	},
	{
		description: 'Ablations, metrics and checkpoint promotion',
		icon: Activity,
		id: 'evaluation',
		phase: 5,
		title: 'Evaluation laboratory'
	},
	{
		description: 'Launch profiles, resources and production health',
		icon: Gauge,
		id: 'runtime',
		phase: 6,
		title: 'Runtime and production'
	}
];
