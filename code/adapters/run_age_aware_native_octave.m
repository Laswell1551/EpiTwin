function run_age_aware_native_octave()
% Execute the unmodified official FPBI entry point and export its workspace.
%
% Required environment variables:
%   EPISYNC_PROJECT_ROOT  repository root
%   EPISYNC_NATIVE_OUT    output .mat path

project_root = getenv("EPISYNC_PROJECT_ROOT");
if isempty(project_root)
    error("EPISYNC_PROJECT_ROOT is not set");
end

native_output = getenv("EPISYNC_NATIVE_OUT");
if isempty(native_output)
    error("EPISYNC_NATIVE_OUT is not set");
end

set(0, "defaultfigurevisible", "off");
fpbi_root = fullfile( ...
    project_root, "external_baselines", "Age-Aware-Remote-MDP", "FPBI" ...
);
if ~isfolder(fpbi_root)
    error("Official FPBI directory is missing: %s", fpbi_root);
end

cd(fpbi_root);

% This is the official, unmodified entry point.  It starts with `clear all`,
% so paths needed after execution are recovered from environment variables.
FPBI_Main;

native_output = getenv("EPISYNC_NATIVE_OUT");
output_dir = fileparts(native_output);
if ~isfolder(output_dir)
    mkdir(output_dir);
end

save( ...
    "-mat7-binary", native_output, ...
    "p", "delay", "distribution", "P", "R", "kmax", ...
    "h_opt_p", "h_opt_AoI_p", "h_opt_zero_p", ...
    "age_opt", "age_hoptvalue", "age_zero", ...
    "taustar", "aistar", "aistar_AoI", "aistar_zero", ...
    "expectation_frequency", "expectation_frequency_zero", ...
    "expectation_frequency_age" ...
);

close all;
fprintf("Wrote native FPBI workspace: %s\n", native_output);
end
