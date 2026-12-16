export type NyxOperatingProfileSource =
	| { kind: 'native' }
	| { kind: 'manual' }
	| { kind: 'file'; fileName: string };

export interface NyxOperatingProfile {
	createdAt: string;
	description: string;
	id: string;
	name: string;
	prompt: string;
	source: NyxOperatingProfileSource;
	updatedAt: string;
}

export interface NyxWorkstationConfig {
	activeProfileId: string;
	profiles: NyxOperatingProfile[];
	schema: 'nyx.workstation.v1';
}
