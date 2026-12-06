function results = fit_wm_with_memtoolbox(inputDir, outputDir)
% Fit WM errors using published MemToolbox models and a numeric mle interface.
% MATLAB R2020b+ and Statistics and Machine Learning Toolbox are required.
% Run: results = fit_wm_with_memtoolbox;
% Or:  results = fit_wm_with_memtoolbox('D:\data','D:\wm_results');
% This file reads/groups/exports data. It does NOT implement a fitting engine.
% MemToolbox: Suchow, Brady, Fougnie & Alvarez (2013), doi:10.1167/13.10.9.
% Model: Zhang & Luck (2008), doi:10.1038/nature06860, with free bias mu.
% Output parameters, trials, MAT records and plots are separated into HPL/
% and LPL/ subfolders. Replace the old main file beside the existing toolbox.
% Group-average parameter and error-distribution plots are saved in
% group_average/. Session means are averaged within participant first.

%% EDIT THESE SETTINGS
INPUT_DIR = 'C:\Users\hlqst\Desktop\博士论文素材稿\博士论文实验\jan’s ideas\实验2.5(WM 200 ms）\data\processed_exp2_keep_all_exclude_consecutive_wm\wm_for_memtoolbox';
OUTPUT_DIR = fullfile(INPUT_DIR, 'matlab_wm_results');
TOOLBOX_DIR = fullfile(fileparts(mfilename('fullpath')), 'MemToolbox');
MIN_TRIALS = 20;
FIT_ALL = false;                 % HPL and LPL are always fit; ALL is descriptive.
MAKE_PLOTS = true;
MAKE_GROUP_PLOTS = true;          % Participant-average HPL/LPL reporting figures.
RANDOM_SEED = 20261020;
FIT_ENGINE = 'matlab_numeric_adapter'; % Modern MATLAB: numeric input to mle.
% Published model files are unchanged. This explicitly selected adapter
% preserves their PDF, bounds and starts; it is not upstream MLE.m itself.
% Set 'memtoolbox_original' only for a MATLAB version accepting its struct API.
% Only *.csv directly inside INPUT_DIR are searched. No recursive scanning.

if nargin >= 1 && strlength(string(inputDir)) > 0
    INPUT_DIR = char(inputDir);
    OUTPUT_DIR = fullfile(INPUT_DIR, 'matlab_wm_results');
end
if nargin >= 2 && strlength(string(outputDir)) > 0, OUTPUT_DIR = char(outputDir); end
assert(isfolder(INPUT_DIR), 'Input folder does not exist: %s', INPUT_DIR);
assert(~strcmpi(canonicalPath(INPUT_DIR),canonicalPath(OUTPUT_DIR)), ...
    'Input and output must differ.');
assert(isfile(fullfile(TOOLBOX_DIR,'Setup.m')), ...
    'MemToolbox is missing. Put the unchanged MemToolbox folder beside this file.');
assert(exist('mle','file') ~= 0 && exist('statset','file') ~= 0, ...
    'MATLAB Statistics and Machine Learning Toolbox is required.');
addpath(genpath(TOOLBOX_DIR), '-begin');
apiNames = {'StandardMixtureModel','WithBias','Orientation','MLE'};
apiPaths = struct();
toolboxCanonical = canonicalPath(TOOLBOX_DIR);
for k = 1:numel(apiNames)
    actual = which(apiNames{k});
    assert(startsWith(actual, [toolboxCanonical filesep], 'IgnoreCase', ispc), ...
        'Wrong function on MATLAB path: %s -> %s', apiNames{k}, actual);
    apiPaths.(apiNames{k}) = actual;
end
rng(RANDOM_SEED, 'twister');
FIT_ENGINE=string(FIT_ENGINE);
assert(ismember(FIT_ENGINE,["memtoolbox_original","matlab_numeric_adapter"]), ...
    'Unknown FIT_ENGINE setting.');
fprintf('Running script: %s\nInput folder: %s\nOutput folder: %s\n', ...
    mfilename('fullpath'), INPUT_DIR, OUTPUT_DIR);
fprintf('Search: *.csv in this folder only (no subfolders).\n');
fprintf('Fitting engine: %s (no automatic fallback).\n',FIT_ENGINE);

%% READ WM TRIALS; NO CORRECTNESS, RT, OR 3-SD FILTER IS USED
[usedTrials, fileLog] = loadTrials(INPUT_DIR);
assert(~isempty(usedTrials), 'No eligible formal WM trials found in %s.', INPUT_DIR);
usedTrials = deduplicateTrials(usedTrials);
[groups, groupIDs, groupSessions] = findgroups(usedTrials.participant_id, usedTrials.session);
for j = 1:numel(groupIDs)
    rows = groups == j;
    assert(numel(unique(usedTrials.high_location_index(rows))) == 1, ...
        'High location changes within participant/session %s / %s.', groupIDs(j), groupSessions(j));
    assert(numel(unique(usedTrials.condition_id(rows))) == 1, ...
        'Condition assignment changes within participant/session %s / %s.', groupIDs(j), groupSessions(j));
end
usedTrials.wm_condition = repmat("LPL", height(usedTrials), 1);
usedTrials.wm_condition(usedTrials.wm_probe_pos == usedTrials.high_location_index) = "HPL";
if ~isfolder(OUTPUT_DIR), mkdir(OUTPUT_DIR); end
conditionNames = ["HPL", "LPL"];
if FIT_ALL, conditionNames(end+1) = "ALL"; end
for c = conditionNames
    conditionDir=fullfile(OUTPUT_DIR,char(c));
    if ~isfolder(conditionDir), mkdir(conditionDir); end
    if MAKE_PLOTS && ~isfolder(fullfile(conditionDir,'plots'))
        mkdir(fullfile(conditionDir,'plots'));
    end
end
resultRows = struct([]); fitRecords = struct([]); index = 0;

%% PUBLISHED MODEL; EXPLICITLY SELECTED NUMERIC-INPUT MLE ADAPTER
for j = 1:numel(groupIDs)
    repeatedSession = numel(unique(usedTrials.session(usedTrials.participant_id == groupIDs(j)))) > 1;
    for c = conditionNames
        select = groups == j;
        if c ~= "ALL", select = select & usedTrials.wm_condition == c; end
        errors = usedTrials.signed_error_deg(select);
        n = numel(errors); index = index + 1;
        rr = struct('participant_id',groupIDs(j),'session',groupSessions(j), ...
            'condition_id',usedTrials.condition_id(find(groups==j,1)), ...
            'high_location_index',usedTrials.high_location_index(find(groups==j,1)), ...
            'wm_condition',c,'n_trials',n,'mu_bias_deg',NaN,'g_guess',NaN, ...
            'p_memory',NaN,'sd_deg',NaN,'effective_memory_n',NaN, ...
            'toolbox_loglik',NaN,'loglik_per_orientation_degree',NaN, ...
            'uniform_loglik_per_orientation_degree',-n*log(180), ...
            'fit_status',"not_fit",'review_flags',"",'toolbox_warning',"", ...
            'fit_error',"",'fit_engine',FIT_ENGINE,'multiple_sessions_for_id',double(repeatedSession));
        flags = strings(0,1);
        if n < 100, flags(end+1) = "n_below_100_heuristic_only"; end
        if repeatedSession, flags(end+1) = "same_id_multiple_sessions_review"; end
        record = struct('participant_id',groupIDs(j),'session',groupSessions(j), ...
            'wm_condition',c,'errors_deg',errors,'parameters',[], ...
            'adapter_details',[], ...
            'parameter_names',{{'mu','g','sd'}},'model_call', ...
            'Orientation(WithBias(StandardMixtureModel()), [1 3])');
        if n < MIN_TRIALS
            rr.fit_status = "insufficient_trials";
        else
            % Parameters 1 (mu) and 3 (sd) are angles; parameter 2 (g) is not.
            % Give errors in ORIGINAL orientation degrees. Do not double them.
            model = Orientation(WithBias(StandardMixtureModel()), [1 3]);
            assert(isequal(model.paramNames, {'mu','g','sd'}), 'Unexpected toolbox parameter order.');
            data = struct('errors',errors(:));
            lastwarn('');
            try
                if FIT_ENGINE=="memtoolbox_original"
                    [params, toolboxLogLik] = MLE(data, model);
                else
                    [params, toolboxLogLik, adapterDetails] = memtoolbox_mle_numeric_adapter(data, model);
                    record.adapter_details = adapterDetails;
                end
                [warningMessage, warningID] = lastwarn;
                if FIT_ENGINE=="matlab_numeric_adapter"
                    startWarnings=adapterDetails.warning_per_start;
                    startWarnings=startWarnings(strlength(startWarnings)>0);
                    if ~isempty(startWarnings)
                        warningMessage=char(strjoin(unique(startWarnings,'stable')," | "));
                        warningID='WMFit:AdapterStartWarnings';
                    end
                end
                assert(numel(params)==3 && all(isfinite(params)) && isfinite(toolboxLogLik), ...
                    'Toolbox returned nonfinite or unexpected parameters.');
                assert(all(params >= model.lowerbound-1e-8) && all(params <= model.upperbound+1e-8), ...
                    'Toolbox returned parameters outside its own bounds.');
                rr.mu_bias_deg=params(1); rr.g_guess=params(2); rr.sd_deg=params(3);
                rr.p_memory=1-params(2); rr.effective_memory_n=n*rr.p_memory;
                rr.toolbox_loglik=toolboxLogLik;
                % Orientation.pdf omits a parameter-independent Jacobian of 2.
                % Keep MLE's returned likelihood unchanged in toolbox_loglik.
                rr.loglik_per_orientation_degree=toolboxLogLik+n*log(2);
                if strlength(string(warningMessage))>0
                    rr.toolbox_warning=string(warningID)+": "+string(warningMessage);
                    flags(end+1)="toolbox_warning_review";
                end
                if params(2)>=.95, flags(end+1)="high_uniform_weight_precision_unstable"; end
                if params(2)<=1e-6 || params(2)>=1-1e-6, flags(end+1)="guess_weight_at_boundary"; end
                if params(3)>=60, flags(end+1)="broad_memory_component_review"; end
                if params(3)<=.1, flags(end+1)="narrow_component_review"; end
                if abs(params(1))>=89.9, flags(end+1)="bias_near_axial_boundary"; end
                rr.fit_status="toolbox_returned";
                if ~isempty(flags), rr.fit_status="review"; end
                record.parameters=params;
                record.model_start=model.start;
                record.model_bounds=[model.lowerbound;model.upperbound];
                if MAKE_PLOTS
                    try
                        makePlot(data,model,params,rr,fullfile(OUTPUT_DIR,char(c)),index);
                    catch plotError
                        flags(end+1)="plot_failed";
                        warning('WMFit:PlotFailed','Fit retained; plot failed: %s',plotError.message);
                    end
                end
            catch fitError
                message=lower(string(fitError.message));
                stackNames=lower(string({fitError.stack.name}));
                datatypeFailure=(contains(message,"struct") && ...
                    any(contains(message,["single","double","numeric"]))) || ...
                    any(contains(stackNames,"validateinputtypes"));
                if FIT_ENGINE=="memtoolbox_original" && datatypeFailure
                    compatibility=MException('WMFit:OriginalMLECompatibility', ...
                        ['The unchanged MemToolbox MLE.m passed a data struct to MATLAB mle(), ' ...
                         'which this MATLAB version rejects. Original fitting was stopped; ' ...
                         'no replacement engine was selected automatically. Read README and, ' ...
                         'if you choose the supplied compatibility adapter, explicitly set ' ...
                         'FIT_ENGINE = ''matlab_numeric_adapter''. Original error: %s'],fitError.message);
                    compatibility=addCause(compatibility,fitError);
                    throwAsCaller(compatibility);
                end
                rr.fit_status="fit_failed"; rr.fit_error=string(fitError.message);
                warning('WMFit:FitFailed','%s / %s / %s: %s',groupIDs(j),groupSessions(j),c,fitError.message);
            end
        end
        if rr.fit_status=="toolbox_returned" && ~isempty(flags), rr.fit_status="review"; end
        rr.review_flags=strjoin(flags,';');
        if ~isfield(record,'model_start'), record.model_start=[]; record.model_bounds=[]; end
        if isempty(resultRows), resultRows=rr; else, resultRows(end+1)=rr; end %#ok<AGROW>
        if isempty(fitRecords), fitRecords=record; else, fitRecords(end+1)=record; end %#ok<AGROW>
        fprintf('%s / %s / %s: n=%d, %s\n',groupIDs(j),groupSessions(j),c,n,rr.fit_status);
    end
end
results=struct2table(resultRows);
config=struct('input_directory',INPUT_DIR,'output_directory',OUTPUT_DIR, ...
    'toolbox_directory',toolboxCanonical,'toolbox_function_paths',apiPaths, ...
    'minimum_trials',MIN_TRIALS,'fit_all',FIT_ALL,'random_seed',RANDOM_SEED, ...
    'fit_engine',FIT_ENGINE,'free_parameters',{{'mu','g','sd'}}, ...
    'orientation_period_deg',180,'wm_error_trimming','none', ...
    'output_layout','separate_condition_subfolders', ...
    'make_group_plots',MAKE_GROUP_PLOTS, ...
    'group_average_policy','paired valid sessions; session means within participant; equal participant weights', ...
    'n_below_100_flag','heuristic review flag, not a validated exclusion threshold');
for c = conditionNames
    conditionDir=fullfile(OUTPUT_DIR,char(c));
    conditionResults=results(results.wm_condition==c,:);
    if c=="ALL"
        conditionTrials=usedTrials;
    else
        conditionTrials=usedTrials(usedTrials.wm_condition==c,:);
    end
    recordConditions=string({fitRecords.wm_condition});
    conditionFits=fitRecords(recordConditions==c);
    conditionConfig=config;
    conditionConfig.output_condition=c;
    conditionConfig.condition_output_directory=conditionDir;
    writetable(conditionResults,fullfile(conditionDir, ...
        sprintf('wm_memtoolbox_parameters_%s.csv',c)));
    writetable(conditionTrials,fullfile(conditionDir, ...
        sprintf('wm_memtoolbox_trials_used_%s.csv',c)));
    save(fullfile(conditionDir,sprintf('wm_memtoolbox_fits_%s.mat',c)), ...
        'conditionResults','conditionTrials','conditionFits','conditionConfig','fileLog','-v7.3');
    fprintf('Saved %s: %d condition fits, %d WM trials -> %s\n', ...
        c,height(conditionResults),height(conditionTrials),conditionDir);
end
writetable(fileLog,fullfile(OUTPUT_DIR,'wm_memtoolbox_input_log.csv'));
if MAKE_GROUP_PLOTS
    makeGroupAveragePlots(results,fitRecords,OUTPUT_DIR);
end
fprintf('Completed %d condition fits and %d unique WM trials; files saved separately by condition.\n', ...
    height(results),height(usedTrials));
fprintf('Review flags are diagnostics, not automatic participant exclusion criteria.\n');
end

function [D,logTable] = loadTrials(inputDir)
files=dir(fullfile(inputDir,'*.csv')); D=table(); logs=struct([]);
skip=["wm_mixture_parameters.csv","wm_trials_used.csv","wm_input_log.csv", ...
    "wm_memtoolbox_parameters.csv","wm_memtoolbox_trials_used.csv","wm_memtoolbox_input_log.csv", ...
    "search_summary_by_participant_condition.csv","wm_summary_by_participant_location.csv","sd_thresholds.csv"];
required=["participant_id","session","condition_id","phase","task","block_number", ...
    "trial_number","high_location_index","wm_probe_pos"];
for k=1:numel(files)
    path=fullfile(files(k).folder,files(k).name);
    item=struct('source_file',string(path),'status',"",'n_csv_rows',0,'n_wm_rows',0,'details',"");
    if ismember(lower(string(files(k).name)),skip) || ...
            contains(lower(files(k).name),'attention') || contains(lower(files(k).name),'awareness')
        item.status="skipped_analysis_or_questionnaire";
    else
        fprintf('Reading candidate: %s\n',path);
        opts=detectImportOptions(path,'VariableNamingRule','preserve');
        opts=setvartype(opts,opts.VariableNames,'string');
        T=readtable(path,opts); names=string(T.Properties.VariableNames); item.n_csv_rows=height(T);
        missing=setdiff(required,names);
        if ~isempty(missing)
            if ~ismember("task",names) && numel(intersect(required,names))<4
                item.status="skipped_nontrial_schema";
            else
                error('WMFit:MissingColumns','%s is missing: %s',path,strjoin(missing,', '));
            end
        else
            select=lower(strip(T.task))=="wm" & lower(strip(T.phase))=="formal";
            if ismember("mode",names), select=select & lower(strip(T.mode))=="main"; end
            if ismember("researcher_preview",names)
                preview=lower(strip(T.researcher_preview));
                assert(all(ismember(preview,["false","true","0","1","0.0","1.0"])), ...
                    'Invalid researcher_preview flag in %s.',path);
                select=select & ismember(preview,["false","0","0.0"]);
            end
            rows=find(select); W=T(select,:); n=height(W);
            if n==0
                item.status="skipped_no_eligible_wm";
            else
                hasPair=all(ismember(["wm_report_deg","wm_target_orientation_deg"],names));
                hasSigned=ismember("wm_signed_error_deg",names);
                assert(hasPair || hasSigned,'Only absolute errors are insufficient: %s.',path);
                report=nan(n,1); target=nan(n,1); saved=nan(n,1);
                if hasPair, report=num(W,'wm_report_deg'); target=num(W,'wm_target_orientation_deg'); end
                if hasSigned, saved=num(W,'wm_signed_error_deg'); end
                assert(all(~isfinite(saved) | abs(saved)<=90+1e-6),'Saved signed error out of range: %s.',path);
                pair=isfinite(report)&isfinite(target); errors=wrap180(saved);
                computed=wrap180(report-target); both=pair&isfinite(saved);
                assert(all(abs(wrap180(computed(both)-saved(both)))<=1e-6), ...
                    'Saved and recomputed signed errors disagree in %s.',path);
                errors(pair)=computed(pair); valid=isfinite(errors);
                ids=W.participant_id; sessions=W.session;
                assert(all(~ismissing(ids)&strlength(ids)>0&ids==strip(ids)) && ...
                    all(~ismissing(sessions)&strlength(sessions)>0),'Empty/invalid ID or session in %s.',path);
                h=num(W,'high_location_index'); p=num(W,'wm_probe_pos');
                assert(all(ismember(h,[1 3 5 7]))&&all(ismember(p,[1 3 5 7])), ...
                    'WM positions must use global indices 1,3,5,7: %s.',path);
                cond=num(W,'condition_id'); block=num(W,'block_number'); trial=num(W,'trial_number');
                assert(all(ismember(cond,1:8))&&all(isfinite(block))&&all(isfinite(trial)), ...
                    'Invalid condition/block/trial in %s.',path);
                B=table(ids,sessions,cond,h,p,block,trial,report,target,errors, ...
                    repmat(string(path),n,1),rows+1,'VariableNames', ...
                    {'participant_id','session','condition_id','high_location_index','wm_probe_pos', ...
                    'block_number','trial_number','wm_report_deg','wm_target_orientation_deg', ...
                    'signed_error_deg','source_file','source_row'});
                B=B(valid,:); if isempty(D), D=B; else, D=[D;B]; end %#ok<AGROW>
                item.status="included"; item.n_wm_rows=height(B);
                item.details="Invalid/nonfinite error rows omitted: "+string(sum(~valid));
            end
        end
    end
    if isempty(logs), logs=item; else, logs(end+1)=item; end %#ok<AGROW>
end
if isempty(logs)
    logTable=table(strings(0,1),strings(0,1),zeros(0,1),zeros(0,1),strings(0,1), ...
        'VariableNames',{'source_file','status','n_csv_rows','n_wm_rows','details'});
else, logTable=struct2table(logs); end
end

function D = deduplicateTrials(D)
if isempty(D), return; end
keyNames={'participant_id','session','block_number','trial_number'};
g=findgroups(D(:,keyNames)); keep=true(height(D),1);
for k=1:max(g)
    ix=find(g==k); if numel(ix)<2, continue; end
    base=ix(1);
    for q=ix(2:end)'
        assert(D.condition_id(q)==D.condition_id(base) && ...
            D.high_location_index(q)==D.high_location_index(base) && ...
            D.wm_probe_pos(q)==D.wm_probe_pos(base) && ...
            abs(wrap180(D.signed_error_deg(q)-D.signed_error_deg(base)))<1e-6, ...
            'Conflicting duplicate trial: %s / %s / trial %g.',D.participant_id(q),D.session(q),D.trial_number(q));
        for name={'wm_report_deg','wm_target_orientation_deg'}
            values=D.(name{1});
            if isfinite(values(q))&&isfinite(values(base))
                assert(abs(wrap180(values(q)-values(base)))<1e-6,'Conflicting duplicate angle.');
            end
        end
        keep(q)=false;
    end
end
if any(~keep), fprintf('Skipped %d identical participant/session/trial copies.\n',sum(~keep)); end
D=D(keep,:);
end

function value = num(T,name)
value=str2double(T.(name));
end
function value = wrap180(value)
value=mod(value+90,180)-90;
end
function value = canonicalPath(path)
file=java.io.File(path); value=char(file.getCanonicalPath());
end
function makePlot(data,model,params,row,outputDir,index)
fig=figure('Visible','off','Color','w'); cleanup=onCleanup(@()close(fig)); %#ok<NASGU>
histogram(data.errors,linspace(-90,90,19),'Normalization','pdf','FaceColor',[.55 .70 .82]); hold on;
x=linspace(-90,90,1001)'; plotData=struct('errors',x); args=num2cell(params);
y=2*model.pdf(plotData,args{:}); % Published PDF, normalized per original orientation degree.
plot(x,y,'r-','LineWidth',1.7); plot([-90 90],[1 1]/180,'k--','LineWidth',1);
xlim([-90 90]); xlabel('Signed orientation error (degrees)'); ylabel('Probability density per degree');
legend('Observed errors','MemToolbox fit','Uniform reference','Location','best');
title(sprintf('%s / %s / %s, n=%d\nmu=%.2f deg, g=%.3f, SD=%.2f deg', ...
    row.participant_id,row.session,row.wm_condition,row.n_trials,params(1),params(2),params(3)), ...
    'Interpreter','none');
label=regexprep(char(row.participant_id+"_"+row.session+"_"+row.wm_condition),'[^A-Za-z0-9_-]','_');
exportgraphics(fig,fullfile(outputDir,'plots',sprintf('%03d_%s.png',index,label)),'Resolution',150);
end

function [groupSummary,participantMeans,inclusion] = makeGroupAveragePlots(results,fitRecords,outputDir)
% Descriptive group plots: average sessions within PID, then weight PIDs equally.
% Require valid HPL AND LPL fits from the SAME session. Review flags are retained.
% No new model is fitted, no trials are pooled across participants, and no
% arithmetic average of the axial bias parameter mu is calculated.
out=fullfile(outputDir,'group_average'); if ~isfolder(out), mkdir(out); end
conditions=["HPL","LPL"]; metrics=["g_guess","p_memory","sd_deg"];
colours=[0.12 0.40 0.69;0.85 0.36 0.12];
edges=-90:10:90; centres=(edges(1:end-1)+edges(2:end))/2;
x=linspace(-90,90,1001)';
state=rng; rngCleanup=onCleanup(@()rng(state)); %#ok<NASGU>
model=Orientation(WithBias(StandardMixtureModel()),[1 3]);
[groupIndex,ids,sessions]=findgroups(results.participant_id,results.session);
inclusion=table(ids,sessions,false(numel(ids),1),strings(numel(ids),1), ...
    'VariableNames',{'participant_id','session','used_for_group_average','reason'});
recordIDs=string({fitRecords.participant_id}); recordSessions=string({fitRecords.session});
recordConditions=string({fitRecords.wm_condition});
sessionIDs=strings(0,1); sessionParameters=zeros(0,2,3);
sessionHist=zeros(0,numel(centres),2); sessionCurves=zeros(0,numel(x),2);
sessionReview=false(0,2); nValidSessions=0;
for j=1:numel(ids)
    idx=zeros(1,2); rec=zeros(1,2); reason="";
    histograms=zeros(2,numel(centres)); curves=zeros(2,numel(x));
    for c=1:2
        rr=find(groupIndex==j & results.wm_condition==conditions(c));
        if numel(rr)~=1, reason="missing_or_duplicate_condition_result"; break; end
        row=results(rr,:); values=[row.mu_bias_deg,row.g_guess,row.sd_deg];
        goodStatus=ismember(row.fit_status,["toolbox_returned","review"]);
        if ~goodStatus || any(~isfinite(values)) || values(2)<0 || values(2)>1 || values(3)<0
            reason="failed_or_unavailable_paired_fit"; break;
        end
        fr=find(recordIDs==ids(j) & recordSessions==sessions(j) & recordConditions==conditions(c));
        if numel(fr)~=1 || numel(fitRecords(fr).parameters)~=3
            reason="missing_or_duplicate_fit_record"; break;
        end
        errors=fitRecords(fr).errors_deg(:);
        if isempty(errors) || any(~isfinite(errors)) || any(errors < -90 | errors >=90)
            reason="invalid_error_record"; break;
        end
        params=fitRecords(fr).parameters; args=num2cell(params);
        data=struct('errors',x); density=2*model.pdf(data,args{:});
        if numel(density)~=numel(x) || any(~isfinite(density)) || any(density<0)
            reason="invalid_fitted_density"; break;
        end
        idx(c)=rr; rec(c)=fr;
        histograms(c,:)=histcounts(errors,edges,'Normalization','pdf');
        curves(c,:)=density(:)';
    end
    if strlength(reason)>0
        inclusion.reason(j)=reason; continue;
    end
    inclusion.used_for_group_average(j)=true;
    inclusion.reason(j)="paired_session_included_review_flags_retained";
    nValidSessions=nValidSessions+1; sessionIDs(nValidSessions,1)=ids(j);
    for c=1:2
        row=results(idx(c),:);
        sessionParameters(nValidSessions,c,:)=reshape([row.g_guess,1-row.g_guess,row.sd_deg],1,1,3);
        sessionHist(nValidSessions,:,c)=histograms(c,:);
        sessionCurves(nValidSessions,:,c)=curves(c,:);
        sessionReview(nValidSessions,c)=strlength(row.review_flags)>0 || row.fit_status=="review";
    end
end
participantIDs=unique(sessionIDs,'stable'); n=numel(participantIDs);
P=nan(n,2,3); H=nan(n,numel(centres),2); C=nan(n,numel(x),2);
participantMeans=table(strings(0,1),strings(0,1),zeros(0,1),zeros(0,1), ...
    zeros(0,1),zeros(0,1),false(0,1),'VariableNames', ...
    {'participant_id','wm_condition','g_guess','p_memory','sd_deg','n_sessions_used','review_flags_present'});
sessionCounts=zeros(n,1);
for j=1:n
    s=find(sessionIDs==participantIDs(j)); sessionCounts(j)=numel(s);
    for c=1:2
        P(j,c,:)=mean(sessionParameters(s,c,:),1);
        H(j,:,c)=mean(sessionHist(s,:,c),1);
        C(j,:,c)=mean(sessionCurves(s,:,c),1);
        participantMeans(end+1,:)={participantIDs(j),conditions(c),P(j,c,1),P(j,c,2), ...
            P(j,c,3),numel(s),any(sessionReview(s,c))}; %#ok<AGROW>
    end
end
groupSummary=table(strings(0,1),strings(0,1),zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
    'VariableNames',{'metric','wm_condition','n_participants','mean','between_participant_sd','sem'});
for m=1:3
    for c=1:2
        values=reshape(P(:,c,m),n,1); [average,sd,se]=groupMeanSEM(values);
        groupSummary(end+1,:)={metrics(m),conditions(c),n,average,sd,se}; %#ok<AGROW>
    end
end
writetable(groupSummary,fullfile(out,'group_average_summary.csv'));
writetable(participantMeans,fullfile(out,'group_average_participant_means.csv'));
writetable(inclusion,fullfile(out,'group_average_inclusion.csv'));
if n==0
    note='No participant has an eligible paired HPL/LPL session. See group_average_inclusion.csv.';
    groupEmptyFigure(out,'group_average_parameters.png',note);
    groupEmptyFigure(out,'group_average_error_distributions.png',note);
    warning('WMFit:NoGroupPairs','%s',note); return;
end
reviewCount=sum(sessionReview(:)); repeatCount=sum(sessionCounts>1);
if n>1, semNote='Error bars: SEM across participants.';
else, semNote='N=1: SEM is undefined; no error bars are drawn.'; end
footer=sprintf(['N=%d participants, %d paired sessions. %s\n' ...
    'Sessions averaged within participant (%d repeated IDs); review-flagged session/condition fits retained: %d.'], ...
    n,nValidSessions,semNote,repeatCount,reviewCount);

% Parameter means: each thin line links the same participant's two conditions.
fig=figure('Visible','off','Color','w','Position',[100 100 1050 570]);
figCleanup=onCleanup(@()close(fig)); %#ok<NASGU>
if n>1, offsets=linspace(-.055,.055,n)'; else, offsets=0; end
for panel=1:2
    metricIndex=[1 3]; m=metricIndex(panel);
    ax=subplot(1,2,panel); hold(ax,'on');
    for j=1:n
        plot(ax,[1 2]+offsets(j),reshape(P(j,:,m),1,2),'-', ...
            'Color',[.78 .78 .78],'LineWidth',.7,'HandleVisibility','off');
    end
    for c=1:2
        values=reshape(P(:,c,m),n,1); [average,~,se]=groupMeanSEM(values);
        scatter(ax,c+offsets,values,24,colours(c,:),'filled','MarkerFaceAlpha',.55);
        if n>1
            errorbar(ax,c,average,se,'d','Color',colours(c,:),'MarkerFaceColor',colours(c,:), ...
                'MarkerEdgeColor','k','MarkerSize',9,'LineWidth',2,'CapSize',12);
        else
            plot(ax,c,average,'d','Color',colours(c,:),'MarkerFaceColor',colours(c,:), ...
                'MarkerEdgeColor','k','MarkerSize',9);
        end
    end
    set(ax,'XTick',[1 2],'XTickLabel',{'HPL','LPL'},'FontSize',12,'Box','off'); xlim(ax,[.65 2.35]);
    if m==1
        ylabel(ax,'Guess rate (g)'); title(ax,'Uniform component weight'); ylim(ax,[-.03 1.03]);
    else
        ylabel(ax,'Memory SD (degrees)'); title(ax,'Memory precision: lower SD = higher precision');
        yl=ylim(ax); ylim(ax,[min(0,yl(1)) yl(2)]);
    end
    pos=get(ax,'Position'); pos(2)=.23; pos(4)=.65; set(ax,'Position',pos);
end
annotation(fig,'textbox',[.05 .025 .9 .13],'String',footer,'EdgeColor','none', ...
    'FontSize',10,'HorizontalAlignment','center','Interpreter','none');
exportgraphics(fig,fullfile(out,'group_average_parameters.png'),'Resolution',300);
clear figCleanup;

% Average each person's histogram and fit curve; never fit pooled trials.
fig=figure('Visible','off','Color','w','Position',[100 100 1150 580]);
figCleanup=onCleanup(@()close(fig)); %#ok<NASGU>
axesHandles=gobjects(1,2); top=1/180;
for c=1:2
    ax=subplot(1,2,c); axesHandles(c)=ax; hold(ax,'on');
    [meanHist,~,seHist]=groupMeanSEM(reshape(H(:,:,c),n,numel(centres)));
    meanCurve=mean(reshape(C(:,:,c),n,numel(x)),1);
    observed=bar(ax,centres,meanHist,1,'FaceColor',colours(c,:),'FaceAlpha',.35,'EdgeColor','none');
    if n>1
        errorbar(ax,centres,meanHist,seHist,'k.','LineWidth',.75,'CapSize',3,'HandleVisibility','off');
    end
    curve=plot(ax,x,meanCurve,'Color',colours(c,:),'LineWidth',2);
    uniform=plot(ax,[-90 90],[1 1]/180,'k--','LineWidth',1);
    if n>1, top=max([top,max(meanHist+seHist),max(meanCurve)]);
    else, top=max([top,max(meanHist),max(meanCurve)]); end
    xlim(ax,[-90 90]); xlabel(ax,'Signed orientation error (degrees)');
    ylabel(ax,'Probability density per degree'); title(ax,sprintf('%s: participant-averaged errors and fits',conditions(c)));
    set(ax,'FontSize',11,'Box','off');
    legend(ax,[observed curve uniform],{'Mean observed density','Mean individual fitted density','Uniform reference'}, ...
        'Location','northeast','FontSize',9);
    pos=get(ax,'Position'); pos(2)=.23; pos(4)=.65; set(ax,'Position',pos);
end
for c=1:2, ylim(axesHandles(c),[0 top*1.13]); end
annotation(fig,'textbox',[.05 .025 .9 .13],'String',footer,'EdgeColor','none', ...
    'FontSize',10,'HorizontalAlignment','center','Interpreter','none');
exportgraphics(fig,fullfile(out,'group_average_error_distributions.png'),'Resolution',300);
fprintf('Group averages saved: N=%d distinct participant IDs -> %s\n',n,out);
end

function [average,sd,se] = groupMeanSEM(values)
n=size(values,1);
if n==0
    average=nan(1,size(values,2)); sd=average; se=average;
elseif n==1
    average=mean(values,1); sd=nan(size(average)); se=sd;
else
    average=mean(values,1); sd=std(values,0,1); se=sd/sqrt(n);
end
end

function groupEmptyFigure(out,name,note)
fig=figure('Visible','off','Color','w','Position',[100 100 1000 420]);
cleanup=onCleanup(@()close(fig)); %#ok<NASGU>
annotation(fig,'textbox',[.08 .3 .84 .4],'String',note,'EdgeColor','none', ...
    'FontSize',15,'HorizontalAlignment','center','Interpreter','none');
exportgraphics(fig,fullfile(out,name),'Resolution',200);
end
