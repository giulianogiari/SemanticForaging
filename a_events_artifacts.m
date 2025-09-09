%
% @author: giuliano giari, giuliano.giari@gmail.com
%
%
% get artifact timings as marked by R.M. and return a table that can be
% used to remove these events in fieldtrip.
% this is implemented as part of the eeg2bids conversion in that it
% requires the start time found in the header data
%

function [events_tbl] = a_events_artifacts(sub_id, hdr, opt)
% get options
if nargin == 2
    if ismac
        opt=jsondecode(fileread('/Volumes/Projects/SemanticForaging/code/analysis/sf_config.json'));
        opt.PATH = opt.PATH.MAC;
    elseif isunix
        opt=jsondecode(fileread('/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/code/analysis/sf_config.json'));
        opt.PATH = opt.PATH.SERVER;
    end
end

% add fieldtrip path
addpath(opt.PATH.ft);
ft_defaults;
% add code path
addpath(opt.PATH.code)

%%
% read the csv file with artifact times marked
artifacts_csv_fname = fullfile(opt.PATH.raw, sub_id, 'artifacts', ...
    sprintf('%s_artifacts.csv', sub_id));


fprintf('\nloading the artifacts events as defined by R.M.')
% load the csv file
artifacts_csv = readtable(artifacts_csv_fname, 'VariableNamingRule','preserve');
% get the start time of the recording
if strcmp(sub_id, 'sub-03')
    hdr = ft_read_header([opt.PATH.raw, 'sub-03/ieeg/eeg_part_1/MA1101JP.EEG']);
end
startTime = timeofday(datetime(sprintf('%s %s', hdr.orig.startdate, hdr.orig.starttime)));
% make a time vector relative to start time
timeVec = startTime + seconds((0:hdr.nSamples) / hdr.Fs);

% initialize output structure
out.onset = []; out.category = []; out.trial_type = {}; out.duration = [];
% for each event
for iEvent = 1 : height(artifacts_csv)
    % evaluate only the artifacts that occur in this run
    if max(timeVec) > artifacts_csv.onset(iEvent) && ...
            min(timeVec) < artifacts_csv.onset(iEvent)

        % find the indices of the onset and offset of the event
        onsetInd = find(timeVec == artifacts_csv.onset(iEvent));
        offsetInd = find(timeVec == artifacts_csv.offset(iEvent));
        % check that they match the onset/offset as defined in the table
        assert(timeVec(offsetInd)==artifacts_csv.offset(iEvent))
        assert(timeVec(onsetInd)==artifacts_csv.onset(iEvent))
        % define the time point of the event with respect to the recording start
        % and the artifact duration
        out.onset = [out.onset; onsetInd / hdr.Fs];
        out.duration = [out.duration; (offsetInd - onsetInd)/hdr.Fs];
        out.trial_type = [out.trial_type; "artifact"];
        out.category = [out.category; "epileptic"];
    end
end
fprintf('\n%i/%i artifacts occurred in this run.', length(out.onset), height(artifacts_csv))

events_tbl = struct2table(out);

end
