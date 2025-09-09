%
% @author, giuliano giari, giuliano.giari@gmail.com
%
% ------------------ convert eeg files to bids format ------------------- %
% this is using fieldtrip in that the conversion from nihon koden to
% brainvision is available only there
% https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/04-intracranial-electroencephalography.html
%

function a_eeg2bids(sub_id, opt)
%% DEAL WITH INPUT
%if no input was given, ask for it
if nargin == 0
    i_sub = input('insert subject number: ', 's');
    if ~ isstring(i_sub)
        i_sub = num2str(i_sub);
    end
    % make it bids-like
    sub_id = sprintf('sub-%02s', i_sub);
else
    if isnumeric(sub_id)
       sub_id = num2str(sub_id);
    end
    if ~ startsWith(sub_id, 'sub-')
       sub_id = sprintf('sub-%02s', sub_id);
    end
end

if ~ ischar(sub_id)
   sub_id = char(sub_id);
end

% get options
if nargin <= 1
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

% CHECK WHETHER DATA EXIST
% define subject folder and create it if it doesnt exist
sub_path = fullfile(opt.PATH.bids, sub_id);
if exist(sub_path, 'dir') == 0
    mkdir(sub_path)
end
% check whether files exist, if so throw an error
if length(dir(fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
        sprintf('%s_task-foraging_run*_ieeg.eeg', sub_id))))==2
    fprintf('\nfiles already exist')
    return
end

fprintf('\nconverting the ieeg data from nihon koden to brainvision in BIDS format.')

%% PROCESS CHANNELS INFORMATION
% clean up the csv from the anatomical image. we will use this to obtain
% information about the channels and rearrange the ieeg data in this order

fprintf('\nprocessing channel information.')
% load channel info from the slicer file. put together the csvs if there
% are two hemispheres
channels_tbl_list = dir(fullfile(opt.PATH.raw, sub_id, 'slicer', 'data', '*desikan*.fcsv'));
channels_tbl = table();
for i_tbl = 1 : length(channels_tbl_list)
    channels_tbl=[channels_tbl;
        readtable(fullfile(channels_tbl_list(i_tbl).folder, channels_tbl_list(i_tbl).name), ...
        delimitedTextImportOptions('DataLines',4, 'Delimiter', ',', ...
        'VariableNames',{'1', 'x', 'y', 'z', '2', '3', '4', '5', '6', '7', '8', 'name', 'desc', '9'}, ...
        'SelectedVariableNames', {'name', 'x', 'y', 'z', 'desc'},...
        'VariableTypes', {'string', 'double', 'double', 'double',...
        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'string', 'string', 'char'}))];
end
% clean up the desc field and create two fields based on the most likely region
% based on the desikan killany atlas
Region={}; Probability={};
for iRow = 1:height(channels_tbl)
    if ismissing(channels_tbl.desc(iRow))
        Region{iRow, 1} = '';
        Probability{iRow, 1} = nan;
    else
        strSplit = strsplit(strip(channels_tbl.desc(iRow)) , ',');
        regionSplit = strsplit(strSplit{1}, '-');
        Region{iRow, 1} = regionSplit{end};
        Probability{iRow, 1} = strSplit{2};
    end
end
channels_tbl.dkRegion = string(Region);
channels_tbl.dkProbability= string(Probability);
channels_tbl = removevars(channels_tbl, 'desc');

% store information about the hemisphere
% contacts on the left are identified with an apex after the letter.
% search for it in the contact id string, if its present the contact is in
% the left hemisphere
apex_position = strfind(channels_tbl.name, "'");
isright = cellfun(@isempty, apex_position);

channels_tbl.Hemisphere = cell(height(channels_tbl),1);
channels_tbl.Hemisphere(isright) = cellstr('R');
channels_tbl.Hemisphere(~isright) = cellstr('L');

% find contacts that are in custom rois
channels_tbl.customRegion = repmat({''}, height(channels_tbl),1);
channels_tbl.electricalRegion = repmat({''}, height(channels_tbl),1);

% medial temporal.
% use the electrical definition by R.M. or use the anatomical found in the slicer
fprintf('\nuse contacts electrical localization performed by R.M.')
coi_csv = readtable(sprintf('%s%s/contacts/%s_coi.csv', opt.PATH.raw, sub_id, sub_id));
[~, IA, IB]  = intersect(cellstr(channels_tbl.name), coi_csv.channel, 'stable');
assert(isequal(channels_tbl.name(IA), coi_csv.channel(IB)))
channels_tbl.electricalRegion(IA) = coi_csv.region(IB);
mtl_ind = ismember(channels_tbl.electricalRegion, 'Hip') | contains(channels_tbl.electricalRegion, 'entorhinal') ...
    | contains(channels_tbl.electricalRegion, 'parahippocampal');
channels_tbl.customRegion(mtl_ind) = cellstr('MTL');

% now find the shaft label of contacts that are in mtl
% unique(string(regexp(coi_csv.channel(ind), '^[a-zA-Z]+', 'match')))
% adapted from ft_prepare_montage line 161
mtl_shaft_list = cell(length(sum(mtl_ind)), 1);
channels_tbl.shaft_id = cell(height(channels_tbl), 1);
k = 1;
for i_ch = 1 : height(channels_tbl)
    tmp=regexp(channels_tbl.name(i_ch), "\d", 'split');
    if any(i_ch == find(mtl_ind))
        mtl_shaft_list{k} = tmp{1};
        k = k+1;
    end
    channels_tbl.shaft_id{i_ch} =  tmp{1};
end
mtl_shaft_list = unique(mtl_shaft_list);

% now find the other contacts on this shaft and keep only those that are
% different from wm/unk and mtl
shaft_ind=cellfun(@(x) startsWith(x, mtl_shaft_list), channels_tbl.name);
toRemoveDK = cellfun(@(x) contains(x, {'Wm', 'Unk', 'Hip', 'entorhinal', 'parahippocampal', 'Vent', 'Amy'}), channels_tbl.dkRegion);
toRemoveRM = cellfun(@(x) isempty(x), channels_tbl.electricalRegion);
control_ind = shaft_ind & (~ toRemoveDK | ~ toRemoveRM) & ~ mtl_ind;
channels_tbl.customRegion(control_ind) = cellstr('LTL');

% set channel status based on visual channel inspection (R.M. 23/09/11 and 24/07/05)
status(1:height(channels_tbl), 1) = cellstr('good');
status_description(1:height(channels_tbl), 1) = cellstr('n/a');
fprintf('\nset channel status based on visual inspection by R.M.')
coi_csv = readtable(sprintf('%s%s/contacts/%s_coi.csv', opt.PATH.raw, sub_id, sub_id));
for iCoi = 1 : height(coi_csv)
    coiInd = find(ismember(channels_tbl.name, coi_csv.channel{iCoi}));
    status(coiInd, 1) = coi_csv.status(iCoi);
    status_description(coiInd, 1) = coi_csv.status_description(iCoi);
end

% set electrodes labeled with L as bad,
isL = ismember(channels_tbl.shaft_id, "L") | ismember(channels_tbl.shaft_id, "L'");
if any(isL)
    status(isL) = cellstr('bad');
    status_description(isL) = cellstr('L==lesion');
end

% checks:
% - indices are consecutive
% - difference between consecutive numbers is 1
for this_shaft_id = unique(channels_tbl.shaft_id)
    % get the index of the channels belonging to this group/shaft
    shaft_ind = ismember(channels_tbl.shaft_id, this_shaft_id{1});
    % check that these indices are consecutive
    assert(all(diff(find(shaft_ind))==1))
    % get the numbers of each channel in the group/shaft
    splitStrings=cellfun(@(x) regexp(x, this_shaft_id{1}, 'split'), channels_tbl.name(shaft_ind), ...
        'UniformOutput', false);
    this_shaft_num = [];
    for i = 1:length(splitStrings)
        this_shaft_num = [this_shaft_num; str2num(splitStrings{i}{~ cellfun(@isempty, splitStrings{i})})];
    end
    % check that the difference between consecutive numbers is 1
    assert(all(diff(this_shaft_num)==1))
end

clearvars -except sub_id opt channels_tbl sub_path status status_description

%% PROCESS DATA
% here we have a for loop to account for the presence of multiple folders
% (i.e., subjects 6 onwards) meaning that runs were saved separately. if
% there is only one folder runs were saved together

% get a list of all the eeg files
if any(str2double(regexp(sub_id, '\d+', 'match')) == [1, 2, 4])
    eeg_list = dir(fullfile(opt.PATH.raw, sub_id, 'ieeg*'));
    % keep only directories
    eeg_list = eeg_list([eeg_list.isdir]);
elseif strcmp(sub_id, "sub-03")
    if ~ exist(sprintf('%s/%s/', fullfile(opt.PATH.raw, sub_id, 'ieeg'), sub_id), 'file')==2
        % for this participant two files are present but are not separate runs
        % we now merge them
        data = [];
        for fname = ["ieeg/eeg_part_1/MA1101JP.EEG", ...
                "ieeg/eeg_part_2/MA1101JQ.EEG"]
            data = [data, ft_read_data(fullfile(opt.PATH.raw, sub_id, char(fname)))];
        end
        hdr = ft_read_header(fullfile(opt.PATH.raw, sub_id, char(fname)));
        % get sex and age at this stage
        ft_write_data(sprintf('%s/%s/', fullfile(opt.PATH.raw, sub_id, 'ieeg'), sub_id), ...
            data, 'header', hdr, 'dataformat', 'brainvision_eeg')
    end
    age = '24y'; sex = 'F';
    eeg_list = dir(fullfile(opt.PATH.raw, sub_id, 'ieeg', '*.eeg'));
else
    eeg_list = dir(fullfile(opt.PATH.raw, sub_id, 'ieeg', 'run-*'));
    % keep only directories
    eeg_list = eeg_list([eeg_list.isdir]);
end

% go to output directory because otherwise it throws an error
mkdir(fullfile(sub_path, 'ieeg'))
cd(fullfile(sub_path, 'ieeg'))

for eeg_folder = eeg_list'
    if strcmp(sub_id, 'sub-03')
        eeg_dir = eeg_folder;
    else
        % get the name of the eeg file in this directory
        eeg_dir = dir(fullfile(eeg_folder.folder, eeg_folder.name, '*.EEG'));
    end

    fprintf('\nprocessing %s...\n', fullfile(eeg_dir.folder, eeg_dir.name))

    % load data and header
    data = ft_read_data(fullfile(eeg_dir.folder, eeg_dir.name));
    hdr = ft_read_header(fullfile(eeg_dir.folder, eeg_dir.name));

    % store information for later use
    if ~strcmp(sub_id, 'sub-03')
        age = char(between(datetime(hdr.orig.patient.Birthday, 'Format', 'yyyy/MM/dd'), ...
            datetime(hdr.orig.startdate), 'Years'));
        sex = upper(hdr.orig.patient.Sex(1));
    end
    % match hdr and contacts table
    [~, tbl_ind, hdr_ind] = intersect(channels_tbl.name, hdr.label, 'stable');
    assert(isequal(hdr.label(hdr_ind), channels_tbl.name(tbl_ind)))

    % reorder table and create elecrodes and contacts tables
    fprintf('\nmatching channels order between data and custom contact information.')
    % create a copy of the channels and electrodes csv according to bids format
    contacts = table(channels_tbl.name(tbl_ind), hdr.chantype(hdr_ind), ...
        hdr.chanunit(hdr_ind), status(tbl_ind), status_description(tbl_ind), channels_tbl.shaft_id(tbl_ind), ...
        'VariableNames', {'name', 'type', 'units', 'status', 'status_description', 'group'});
    electrodes = table(channels_tbl.name(tbl_ind), channels_tbl.x(tbl_ind), ...
        channels_tbl.y(tbl_ind), channels_tbl.z(tbl_ind), ...
        channels_tbl.shaft_id(tbl_ind), channels_tbl.Hemisphere(tbl_ind), ...
        channels_tbl.dkRegion(tbl_ind), channels_tbl.dkProbability(tbl_ind), ...
        channels_tbl.electricalRegion(tbl_ind), channels_tbl.customRegion(tbl_ind), ...
        'VariableNames', {'name', 'x', 'y', 'z', 'group', 'hemisphere', ...
        'dkRegion', 'dkProb', 'electrical_region', 'custom_region'});
    assert(all(contains(electrodes.name, electrodes.group)))
    % save the electrodes csv in the ieeg folder
    writecell([electrodes.Properties.VariableNames; table2cell(electrodes)], ...
        fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
        sprintf('%s_electrodes.tsv', sub_id)), 'filetype','text', 'delimiter','\t');
    % save coordsys json
    % this is taken from 'test_normalize_mni.m
    json = struct();
    json.iEEGCoordinateSystem = 'scanras';
    json.iEEGCoordinateUnits = 'mm';
    fprintf(fopen(fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_coordsystem.json', sub_id)), 'w'), jsonencode(json));
    % reorder data
    data = data(hdr_ind, :);
    % reorder hdr
    hdr.nChans = length(hdr_ind);
    hdr.label = hdr.label(hdr_ind);
    hdr.chanunit = hdr.chanunit(hdr_ind);
    hdr.chantype = hdr.chantype(hdr_ind);

     % make the events table based on trigger in the data
    [events_tbl, run_array, trg_array] = a_events_triggers(...
        fullfile(eeg_dir.folder, eeg_dir.name), opt);
    % update table with
    events_tbl = [events_tbl; a_events_artifacts(sub_id, hdr, opt)];

    %
    % SAVE THE FILE AS BIDS
    %
    % separately for each run
    % if its the first 6 subjects split the cotninuous data, otherwise they
    % were acquired separately. keep only the data from the frist trigger
    % onset to the expected offset of the last experimental period
    for i_run = unique(run_array)
        % get the indices of this run
        run_ind = i_run == run_array;
        % include the indices of the artifacts of this run by selecting all
        % the articats between start and end of the run
        if any(ismember(events_tbl.trial_type, 'artifact'))
            [maxTime, i] = max(events_tbl.onset(run_ind));
            maxTime = maxTime + events_tbl.duration(i);
            minTime = min(events_tbl.onset(run_ind));
            run_ind = events_tbl.onset <= maxTime & events_tbl.onset >= minTime;
        end
        % get the table of this run
        run_events_tbl = events_tbl(run_ind, :);
        % get the start and end time of this run
        run_onset = min(run_events_tbl.onset);
        run_offset = max(run_events_tbl.onset + run_events_tbl.duration);
        % select the corresponding data and update hdr
        run_data = data(:, run_onset * hdr.Fs : run_offset * hdr.Fs);
        % double check that we have the expected number of triggers
        % here we include +-5 s to make sure to include the trigger, in the
        % actual data there are no triggers for the start and end
        if strcmp(sub_id, 'sub-13') && i_run == 1
            trg_run = trg_array(:, (run_onset - 5) * hdr.Fs : end);
        else
            trg_run = trg_array(:, (run_onset - 5) * hdr.Fs : (run_offset+5) * hdr.Fs);
        end
        mask = trg_run > max(trg_run) * .9;
        % find out when it changes to get the onset
        trg_onsets = find(abs(diff(mask)) > 0);
        if strcmp(sub_id, 'sub-13') && i_run == 1
            trg_onsets = [trg_onsets, length(trg_run)];
        end
        for block_id = opt.EXP_INFO.conditions'
            if strcmp(sub_id, 'sub-03') && strcmp(block_id , 'foraging')
                onset_ind = find(abs(diff(trg_onsets) - ...
                    opt.EXP_INFO.block_duration.(block_id{1}) * 1000) < 1113);
            else
                onset_ind = find(abs(diff(trg_onsets) - ...
                    opt.EXP_INFO.block_duration.(block_id{1}) * 1000) <= opt.TRLS.tolerance );
            end
            assert(length(onset_ind) == ...
                opt.EXP_INFO.blocks.(['n_' char(block_id{1})]).(['run' num2str(i_run)]))
        end
        % update the hdr file
        run_hdr = hdr;
        run_hdr.nSamples = size(run_data, 2);
        % update the events table
        run_events_tbl.onset =  run_events_tbl.onset - min(run_events_tbl.onset);
        % write data
        out_fname = sprintf('%s_task-foraging_run-0%i', sub_id, i_run);
        fprintf('\nsaving %s', out_fname)
        ft_write_data(sprintf('%s_ieeg', out_fname), run_data, ...
            'header', run_hdr, 'dataformat', 'brainvision_eeg')
        % write tables
        writecell([run_events_tbl.Properties.VariableNames; table2cell(run_events_tbl)], ...
            fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_events.tsv', out_fname)), 'filetype','text', 'delimiter','\t');
        writecell([contacts.Properties.VariableNames; table2cell(contacts)], ...
            fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_channels.tsv', out_fname)), 'filetype','text', 'delimiter','\t');
        % create sidecar json
        json = struct();
        json.TaskName = 'foraging';
        json.SamplingFrequency = hdr.Fs;
        json.PowerLineFrequency = 50;
        json.SoftwareFilters = 'n/a';
        json.iEEGReference = 'n/a';
        json.RecordingDuration = run_hdr.nSamples / run_hdr.Fs;
        json.SEEGChannelCount = run_hdr.nChans;
        json.RecordingType = 'continuous';
        fprintf(fopen(fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_ieeg.json', out_fname)), 'w'), ...
            jsonencode(json));

        %
        % save physio data in bids format
        %
        ecg_ind = find(ismember(hdr.label, 'EKG'));
        ecg_data = data(ecg_ind, :);
        writematrix(ecg_data, ...
            fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_recording-cardiac_physio.tsv.gz', out_fname)), 'filetype','text', 'delimiter','\t');
        % create sidecar json
        json = struct();
        json.SamplingFrequency = hdr.Fs;
        json.StartTime = 0;
        json.Columns =  "cardiac";
        fprintf(fopen(fullfile(opt.PATH.bids, sub_id, 'ieeg', ...
            sprintf('%s_recording-cardiac_physio.json', out_fname)), 'w'), ...
            jsonencode(json));
    end % run

end

clearvars -except sub_id opt sub_path age sex

%% CONVERT THE AUDIO FILES
fprintf('\nrenaming audio files')

% get all the audio files
audio_list = dir(fullfile(opt.PATH.raw, sub_id, 'audio', 'subject*.wav'));
audio_path = fullfile(opt.PATH.bids, sub_id, 'audio');
if ~ exist(audio_path, 'dir')
    mkdir(audio_path)
end

for audio_dir = audio_list'
    % check if already renamed
    if ~ endsWith(audio_dir.name, 'events.wav')
        % split names into cells
        finfo = strsplit(audio_dir.name, '_');
        % get category id
        cat_id = lower(regexprep(finfo{3}, '[^a-zA-Z0-9\n\.]', ''));
        % get run id
        run_id = ['0' audio_dir.name(regexp(audio_dir.name, 'run', 'end')+1)];
        % get foraging block id
        if strcmp(run_id, '01') || strcmp(run_id, '00')
            order_id = '01';
        elseif strcmp(run_id, '02')
            % in these participants
            if contains(audio_dir.name, 'first_foraging')
                order_id = '01';
            elseif contains(audio_dir.name, 'second_foraging')
                order_id = '02';
            end
        end

        % create filename
        audio_fname = sprintf('%s_task-foraging_run-%s_desc-%s-%s_audio.wav', ...
            sub_id, run_id, cat_id, order_id);

        % rename and copy the file
        success_audio = copyfile(fullfile(audio_dir.folder, [audio_dir.name(1:end-4) '.wav']), ...
            fullfile(audio_path, audio_fname));

        % warn if copying and renaming was not succesful
        if ~ success_audio
            warning('%s not renamed.',...
                fullfile(audio_dir.folder, [audio_dir.name(1:end-4) '.wav']))
        end

        % clear variables from memory to avoid errors due to not entering
        % in the if statements and overwriting with the previous strings
        clearvars audio_fname run_id order_id cat_id finfo
    end

end

% double check that all files were renamed
assert(length(audio_list) == ...
    length(dir(fullfile(opt.PATH.bids, sub_id, 'audio', [sub_id '*audio.wav']))));

% rename also the info about category order
txt_list = dir(fullfile(opt.PATH.raw, sub_id, 'audio', 'run*Order.txt'));
for txt_dir = txt_list'
    % get run id
    run_id = ['0' txt_dir.name(regexp(txt_dir.name, 'run', 'end')+1)];
    fname = sprintf('%s_task-foraging_run-%s_desc-category_order.txt', ...
        sub_id, run_id);
    % rename the file
    success = copyfile(fullfile(txt_dir.folder, txt_dir.name), ...
        fullfile(opt.PATH.bids, sub_id, 'audio', fname));

    % if renaming was succesful delete the old file
    if ~ success
        warning(sprintf('%s not renamed.',...
            fullfile(txt_dir.folder, txt_dir.name)))
    end
end

clearvars -except sub_id opt age sex

%% COPY STRUCTURAL MRI TO ANAT FOLDER
fprintf('\ncopying the T1 image.')
% make anat directory
mkdir(fullfile(opt.PATH.bids, sub_id, 'anat'))
% copy the t1
copyfile(fullfile(opt.PATH.raw, sub_id, 'slicer', 'data', 'ref.nii.gz'), ...
    fullfile(opt.PATH.bids, sub_id, 'anat', sprintf('%s_T1w.nii.gz', sub_id)))

%% participants.tsv
participants_tsv = fullfile(opt.PATH.bids, 'participants.tsv');
if exist(participants_tsv, 'file') == 0
   writecell({'participant_id', 'age', 'sex'; sub_id, age, sex}, ...
       participants_tsv, 'filetype','text', 'delimiter','\t')
else
   t = readtable(participants_tsv, "FileType","text",'Delimiter', '\t');
   lastValInd = height(t);
   t.participant_id(lastValInd+1) = cellstr(sub_id);
   t.age(lastValInd+1) = cellstr(age);
   t.sex(lastValInd+1) = cellstr(sex);
   writecell([t.Properties.VariableNames; table2cell(t)], ...
       participants_tsv, 'filetype','text', 'delimiter','\t')
end

%%
cd(fullfile(opt.PATH.bids, 'code', 'analysis'))

end
