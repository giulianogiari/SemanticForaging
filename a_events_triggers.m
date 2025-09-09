%
% @author: giuliano giari, giuliano.giari@gmail.com
%
%
% find triggers timings from the trigger channel and return a bids-style table
%

function [tbl, run_list, trg_array] = a_events_triggers(dataset, opt, show_figure)

if nargin == 2
    show_figure=false;
end

% initialize output structure
out = struct();

%% FIND EVENTS FROM TRIGGERS
fprintf('\nusing trigger channel to define events onset.\n')
cfg = struct();
if isstruct(dataset)
    cfg.dataset = fullfile(dataset.folder, dataset.name);
else
    cfg.dataset = dataset;
end
cfg.channel = {'DC09'};
trg = ft_preprocessing(cfg);
% get the trigger time series
trg_array = trg.trial{1};
% create a strict binary mask: 1 == onset present
mask = trg_array > max(trg_array) * .9;
% find out when it changes to get the onset
trg_onsets = find(abs(diff(mask)) > 0);
% this participant/run the recording stops 1 s before the last trigger, the
% last resting period is thus of ~59 s instead of 60 s
if contains(dataset, 'sub-13') && contains(dataset, 'run-01')
    trg_onsets = [trg_onsets, length(trg_array)];
end
% trigger_points = find(islocalmax(mask, 'FlatSelection', 'center'))
if show_figure
    figure; hold on
    plot(trg_array)
    plot(mask)
    plot(trg_onsets, 0, '.k')
end

%% DEFINE THE EVENT TYPE
out.onset = []; out.offset = []; out.cond_id = {}; out.duration = [];
for block_id = opt.EXP_INFO.conditions'
    % find the onsets that correspond to each condition
    % now what is ~ 120000 is the 2 min block in which they talk, what is ~
    % 60000 is the resting period between blocks
    % here the duration of the foraging triggers is never exactly 120 s
    % because in the data collection script this duration is controlled
    % with a while loop that continues until the recorded data are < 120 s,
    % this means that the last few milliseconds are lost because it breaks
    if contains(dataset, 'sub-03') && strcmp(block_id , 'foraging')
        onset_ind = find(abs(diff(trg_onsets) - opt.EXP_INFO.block_duration.(block_id{1}) * 1000) ...
            < 1113);
    else
        onset_ind = find(abs(diff(trg_onsets) - opt.EXP_INFO.block_duration.(block_id{1}) * 1000) ...
            <= opt.TRLS.tolerance);
    end
    % store them
    out.onset = [out.onset; trg_onsets(onset_ind)'];
    out.offset = [out.offset; trg_onsets(onset_ind+1)'];
    out.cond_id = [out.cond_id; repelem(string(block_id{1}), length(onset_ind), 1)];
    out.duration = [out.duration, repelem(opt.EXP_INFO.block_duration.(block_id{1}), length(onset_ind))];
    fprintf('\nfound %i events for %s.', length(onset_ind), block_id{1})
end
if show_figure
    plot(out.onset,0, '.g')
    plot(out.offset,0, '.r')
end

% check the number of triggers that have been found to be consistent with
% what we expect
if contains(cfg.dataset, 'run')
    strSplt = strsplit(cfg.dataset, 'run-0');
    run_array = {strSplt{2}(1)};
    n_foraging = opt.EXP_INFO.blocks.n_foraging.(['run' run_array{1}]);
    n_resting = opt.EXP_INFO.blocks.n_resting.(['run' run_array{1}]);
    assert(length(out.onset) == n_foraging + n_resting)
else
    n_foraging = opt.EXP_INFO.blocks.n_foraging.run1 + opt.EXP_INFO.blocks.n_foraging.run2;
    n_resting = opt.EXP_INFO.blocks.n_resting.run1 + opt.EXP_INFO.blocks.n_resting.run2;
    assert(length(out.onset) == n_foraging + n_resting)
    run_array = {'1', '2'};
end

%% FIND CATEGORY ID FROM THE TXT FILE

strSplt = strsplit(dataset, 'sub-');

task_cat_array = {}; rest_cat_array = {}; run_list = {};
for run_id = run_array
    
    % get info about the category order from the file saved during recording
    txt_fname = dir(fullfile(opt.PATH.raw, ...
        sprintf('sub-%s/audio/run%s*.txt', strSplt{2}(1:2), run_id{1})));
    fid = fopen(fullfile(txt_fname.folder, txt_fname.name), 'r');
    cat_order = lower(strsplit(fscanf(fid, '%s'), ','));
    fclose(fid);
    
    % replace citta' famose with citta
    if not(contains(dataset, 'sub-01'))
        cat_order{ismember(cat_order, {'citta''famose', 'citta_famose'})} = 'citta';
    end
    % double the blocks, run 2 foraging was repeated twice
    if strcmp(run_id{1}, '2')
        cat_order = repelem(cat_order, 2);
    end
    
    % combine foraging and resting
    % cat_order = [cat_order, unique(cat_order, 'stable')];
    % store the run id
    run_list = [run_list, repelem(run_id, length(cat_order))];
    
    % combine the runs (if more than 1 eg first participants)
    task_cat_array = [task_cat_array; cat_order'];
    rest_cat_array = [rest_cat_array; unique(cat_order, 'stable')'];
end

% add the resting blocks and convert to matrix
out.cat_id = [task_cat_array; rest_cat_array ];
if length(run_array)==2; n_resting_per_run = n_resting / 2; else; n_resting_per_run = n_resting; end
run_list = cellfun(@str2num, [run_list, repelem(unique(run_array), n_resting_per_run)]);

%% MAKE THE EVENTS CSV
if contains(dataset, 'sub-13') && contains(dataset, 'run-01')
    duration = [out.duration(1:end-1)'; 59];
else
    duration = out.duration';
end
tbl = table(out.onset / trg.fsample, duration, string(out.cond_id), ...
    string(out.cat_id), ...
    'VariableNames', {'onset', 'duration', 'trial_type', 'category'});


end


