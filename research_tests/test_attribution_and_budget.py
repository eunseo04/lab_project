from copy import deepcopy
import pytest

from research.attribution import auxiliary_attribution, verify_counterfactual_snapshot
from research.evolution import Evolution
from research.skills import SecuritySkillPool
from research.upstream import Skill
from test_research import offline, experience


def test_auxiliary_attribution_preserves_inputs_and_shared_reward():
    rows=[{'step':2,'seed':17,'episode_id':0,'policy':'llm','agent':'blue_agent_4',
        'policy_invoked':True,'request_applied':True,'requested_action':'Remove h1',
        'action_status':'TRUE','joint_reward':-3,'mission_phase':0,
        'observation_before':{'h1':{'Processes':[{'PID':41}]}},'observation_after':{'h1':{}}},
        {'step':2,'policy':'rl','agent':'blue_agent_0','requested_action':'Restore h2'}]
    ticks=[{'step':2,'events':[{'kind':'LWF','host':'h2','zone':'other_zone','reward':-3}]}]
    before=deepcopy(rows);result=auxiliary_attribution(rows,ticks)
    assert rows==before and result['reward_unchanged'] and not result['causal_estimate']
    own=result['records'][0]
    assert not own['same_host_official_events'] and own['all_step_green_red_reward_events']
    assert own['joint_reward']==-3 and own['causal_credit']=='unidentified' and not own['policy_input']


def test_counterfactual_eligibility_rejects_same_state_with_different_rng():
    check=verify_counterfactual_snapshot(b'full-state',b'full-state',b'rng-a',b'rng-b')
    assert check['state_equal'] and not check['eligible'] and not check['causal_effect_estimated']


def test_single_rollout_budget_rotates_between_supported_skill_families(offline,monkeypatch):
    pool=SecuritySkillPool(24)
    parents=pool.skills[:2];calls=[]
    exps=[]
    for parent in parents:
        exp=experience();exp.skill=parent.name
        for row in exp.transitions:row.update(seed=17,episode_id=0)
        exps.append(exp)
    ev=Evolution(offline,{'schedule':'paper_batch','gate_mode':'paper_rtg',
        'maintenance_mode':'paper_algorithm1','best_of_n':1,'rollout_verification':True,
        'maximum_rollout_candidates_per_iteration':1},
        rollout_validator=lambda pool,candidate,support:(calls.append(support['parent']) or {'accepted':False,'reason':'fixture_negative_rollout'}))
    monkeypatch.setattr(ev,'evolve',lambda parent,exps:(Skill(parent.name+'_candidate','i',['p'],'t'),'REFINE'))
    monkeypatch.setattr(ev,'probabilities',lambda parent,exps:[0.]*sum(len(exp.transitions) for exp in exps))
    first=ev.update(pool,exps,{'test':0},1)
    second=ev.update(pool,exps,{'test':0},2)
    assert calls==[parents[0].name,parents[1].name]
    assert any(row.get('deferred') for row in first['evolution'])
    assert any(row.get('deferred') for row in second['evolution'])


@pytest.mark.parametrize('pair_count',[20,23])
def test_campaign_cost_preflight_counts_registered_validation_rollouts_and_independent_caps(pair_count):
    from scripts.audit_training_cost import preflight
    protocol={'statistics':{'pilot_n':4},'requested_training_arms':['B2','B4'],
        'configs':{'B4':{'train_episodes':2,'iterations':1,'evolution':{'rollout_verification':True},
            'rollout_validation':{'minimum_pairs':20,'seeds':list(range(pair_count))}}}}
    measured={'status':'measured','episode_upper_seconds':100,'prompt_input_tokens':{'maximum':100},
        'planned_sg_chunks':1,'planned_parents':1,'best_of_n':2,'planned_valid_decisions':2,'uncertainty':'fixture',
        'samples':[{'stage':'sg_chunk','seconds':1,'input_tokens':100,'output_tokens':768},
                   {'stage':'aggregation_candidate','seconds':1,'input_tokens':24576,'output_tokens':768},
                   {'stage':'old_score','seconds':1,'samples':1}]}
    usage={'gpu_hour_cap':8,'gpu_hours':1,'wall_second_cap':10000,'wall_seconds':0}
    result=preflight(protocol,measured,usage,2,'B4')
    assert result['planned_validation_episodes']==2*pair_count
    assert result['parts_seconds']['paired_candidate_validation']==2*((pair_count+1)//2)*100
    assert result['b4_pairs']==pair_count and result['status']=='passed'
    # A wall-hour cap cannot authorize more GPU-hours.
    exhausted={**usage,'gpu_hours':7.99,'wall_second_cap':1000000}
    assert preflight(protocol,measured,exhausted,2,'B4')['status']=='deferred'


@pytest.mark.parametrize('with_b4,environment,updates',[(False,12,2),(True,56,3)])
def test_required_reservation_counts_all_work_and_reprices_remaining_arms(with_b4,environment,updates):
    from scripts.audit_training_cost import campaign_reservation
    labels=['B2','B3']+(['B4'] if with_b4 else [])
    configs={label:{'train_episodes':2,'iterations':1} for label in labels}
    if with_b4:
        configs['B4'].update(evolution={'rollout_verification':True},
            rollout_validation={'minimum_pairs':20,'seeds':list(range(20))})
    protocol={'requested_training_arms':labels,'core_evaluation_labels':['B0','B1','B2'],
        'all_arms_required':True,'configs':configs,'pilot_test_seeds':[31,32],'budget_gpu_hours':30.,
        'maximum_wall_seconds':110000.,'core_evaluation_reservation':{'episode_upper_seconds':100.}}
    reservation=campaign_reservation(protocol,1)
    assert reservation['counts']['optimizer_updates']==updates
    assert reservation['counts']['total_environment_episodes']==environment
    assert reservation['counts']['optimizer_profiles']==updates
    assert reservation['parts_seconds']['sg']>0 and reservation['parts_seconds']['old_new_score']>0
    transfer=campaign_reservation({**protocol,'generalization_requested':True,'generalization_seeds':[99]},1)
    assert transfer['counts']['transfer_episodes']==(len(labels)+2)*4
    progress={'updates':{'B2':1},'collected':{'B2':2,'B3':2},'evaluated_blocks':['core'],
        'profiles':{'B3':{'iteration':1,'parts_seconds':{
            'sg':100000.,'aggregation_best_of_n':10000.,'old_new_score':20000.}}}}
    updated=campaign_reservation(protocol,1,progress=progress,usage={'gpu_hours':1.,'wall_seconds':3600},starting=False)
    assert updated['counts']['optimizer_updates']==updates-1
    assert updated['counts']['paired_validation_episodes']==(40 if with_b4 else 0)
    assert updated['status']=='deferred' and updated['gpu_hour_shortfall']>0


def test_launch_defers_required_work_before_gpu_access(tmp_path,monkeypatch):
    import json,sys
    from research.progress import LEGACY_GPU_AUTHORIZATION
    from scripts import run_campaign as campaign
    ledger=tmp_path/'carry-in.json'
    ledger.write_text(json.dumps({'new_campaign_usage':{'gpu_hours':0.,'sessions':[]}}))
    out=tmp_path/'research_outputs'/'work'
    protocol={'schema':'durable-campaign-v1','gpu_authorization':LEGACY_GPU_AUTHORIZATION,
        'budget_gpu_hours':.5,'maximum_wall_seconds':1800,'maximum_servers':1,
        'prior_physical_usage':{'sources':[str(ledger)]},'configs':{
            label:{'train_episodes':2,'iterations':1} for label in ('B2','B3')},
        'requested_training_arms':['B2','B3'],'core_evaluation_labels':['B0','B1','B2'],
        'all_arms_required':True,'pilot_test_seeds':[71,72],
        'core_evaluation_reservation':{'episode_upper_seconds':100.,'gpu_seconds_estimate':600.},
        'required_work_reservations':[]}
    monkeypatch.setattr(campaign,'ROOT',tmp_path)
    monkeypatch.setattr(campaign,'make_protocol',lambda *args:protocol)
    monkeypatch.setattr(campaign,'available_gpus',lambda *args:pytest.fail('accessed GPU before full reservation'))
    monkeypatch.setattr(sys,'argv',['run_campaign.py','--output',str(out),'--gpu-hours','.5','--wall-hours','.5'])
    campaign.main()
    completion=json.loads((out/'completion.json').read_text())
    assert completion['status']=='deferred_budget'
    assert completion['new_campaign_usage']['sessions']==[]
    assert completion['required_work_reservations'][0]['counts']['total_environment_episodes']==12


def test_seed_plan_blocks_exposed_holdout_and_marks_development_reuse():
    import pytest
    from research.config import validate_seed_plan
    plan={'purpose':'final_evaluation','train':[900001,900003],'validation':list(range(901000,901020)),
        'final_test':[211000,902003],'transfer':[903000],'reserved_final_test':[211000,902003,902004]}
    history={'events':[],'exposed_seeds':[211000,213000,215000]}
    with pytest.raises(ValueError,match='already exposed'):validate_seed_plan(plan,history)
    plan['purpose']='development';result=validate_seed_plan(plan,history)
    assert result['reused_seed_roles']['final_test']==[211000]
    assert result['reserved_unseen_seeds']==[902004] and result['reserved_exposed_seeds']==[211000]
    assert not result['validation_reuse_is_new_independent_sample']
    plan['final_test']=[900001]
    with pytest.raises(ValueError,match='overlap'):validate_seed_plan(plan,history)


def test_seed_plan_applies_noncontiguous_lists_and_variants_do_not_pick_new_holdouts():
    from research.config import variant_config,apply_seed_plan,split_seeds
    c=variant_config('B1-selector-contract');base=variant_config('B1')
    assert c['eval_seed']==base['eval_seed'] and c['seed_use']=='legacy_reproduction'
    plan={'purpose':'final_evaluation','train':[900001,900003],'validation':[],
        'final_test':[902001,902004],'transfer':[903000]}
    c['iterations']=1;c=apply_seed_plan(c,plan,{'events':[],'exposed_seeds':[]})
    assert split_seeds(c,'train')==[900001,900003] and split_seeds(c,'final_test')==[902001,902004]


@pytest.mark.parametrize('role',['final_test','transfer'])
def test_public_selector_seed_is_exposed_in_a_fresh_checkout(tmp_path,role):
    from research.config import seed_exposure_history, validate_seed_plan
    history=seed_exposure_history(tmp_path/'missing-research-outputs')
    plan={'purpose':'final_evaluation','train':[900001],'validation':[],'final_test':[],'transfer':[]}
    plan[role]=[788380683]
    with pytest.raises(ValueError,match='already exposed'):
        validate_seed_plan(plan,history)
    for purpose in ('development','reproduction'):
        plan['purpose']=purpose
        assert validate_seed_plan(plan,history)['reused_seed_roles'][role]==[788380683]


def test_cumulative_budget_ledgers_deduplicate_sessions_and_discover_later_usage(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.run_campaign import recorded_gpu_usage,campaign_budget
    outputs=tmp_path/'research_outputs';parent=outputs/'parent';child=outputs/'child';parent.mkdir(parents=True);child.mkdir()
    first={'id':'one','start':100.,'stop':3700.,'gpu_count':1}
    second={'id':'two','start':4000.,'stop':7600.,'gpu_count':1}
    for folder,sessions in ((parent,[first]),(child,[first,second])):
        (folder/'completion.json').write_text(json.dumps({'new_campaign_usage':{'gpu_hours':len(sessions),'sessions':sessions}}))
    (child/'protocol.json').write_text(json.dumps({'prior_physical_usage':{'sources':[str(parent)]}}))
    assert recorded_gpu_usage([parent,child])['gpu_hours']==2
    monkeypatch.setattr('scripts.run_campaign.ROOT',tmp_path)
    args=SimpleNamespace(usage_ledger=[parent],prior_gpu_hours=1.,gpu_hours=6.1,plan_only=False)
    with pytest.raises(ValueError,match='exceeds'):campaign_budget(args)
    args.gpu_hours=6.;prior,ledger=campaign_budget(args)
    assert prior==2 and ledger['unique_sessions']==2
    args.usage_ledger=[child];args.prior_gpu_hours=0.
    prior,ledger=campaign_budget(args)
    assert prior==2 and ledger['unique_sessions']==2


def test_explicit_gpu_authorization_extends_same_ledger_without_reset(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from research.progress import Journal, LEGACY_GPU_AUTHORIZATION
    from scripts.run_campaign import campaign_budget
    monkeypatch.setattr('scripts.run_campaign.ROOT',tmp_path)
    runs=tmp_path/'research_outputs'
    old=runs/'old';later=runs/'later';old.mkdir(parents=True);later.mkdir()
    completion={'new_campaign_usage':{'gpu_hours':1.,'sessions':[{
        'id':'old','start':0.,'stop':3600.,'gpu_count':1}]}}
    (old/'completion.json').write_text(json.dumps(completion))
    (later/'protocol.json').write_text(json.dumps({'gpu_authorization':LEGACY_GPU_AUTHORIZATION}))
    db=Journal(later/'journal.sqlite3');db.budget_configure(1,3600,now=0)
    db.budget_start('later',1,now=10)
    grant=tmp_path/'approval.json'
    grant.write_text(json.dumps({'scope':LEGACY_GPU_AUTHORIZATION['scope'],'gpu_hour_cap':36.,
        'approval_reference':'synthetic approval fixture','ledger_sources':[str(old)]}))
    args=SimpleNamespace(gpu_hours=34.,wall_hours=36.,usage_ledger=[old],plan_only=False)
    with pytest.raises(ValueError,match='exceeds'):campaign_budget(args,exclude=later)
    args.authorization=grant
    with pytest.raises(ValueError,match='without a completion ledger'):campaign_budget(args)
    db.budget_heartbeat('later',stop=True,now=3610)
    (later/'completion.json').write_text(json.dumps({'new_campaign_usage':db.budget_usage(now=3610)}))
    prior,ledger=campaign_budget(args)
    assert prior==2. and ledger['unique_sessions']==2
    authorization=ledger['authorization']
    assert authorization['gpu_hour_cap']==36. and authorization['sha256']
    args.gpu_hours=34.1
    with pytest.raises(ValueError,match='exceeds'):campaign_budget(args)
    journal=Journal(runs/'future'/'journal.sqlite3')
    journal.budget_configure(34.,125000.,authorization=authorization,prior_gpu_hours=prior)
    with pytest.raises(ValueError,match='change the GPU authorization'):
        journal.budget_configure(34.,125000.,authorization={**authorization,'gpu_hour_cap':40.},prior_gpu_hours=prior)


def test_optional_budget_deferral_does_not_erase_completed_core(tmp_path,monkeypatch):
    import json,threading
    from scripts.run_campaign import run_training_study
    calls=[];states={'episode_cost_upper_seconds':1.}
    class Journal:
        def restore(self,key):return states.get(key)
        def checkpoint(self,key,value):states[key]=value
        def budget_usage(self):return {'gpu_hours':0.,'wall_seconds':0.}
    protocol={'configs':{'B2':{'train_episodes':2,'iterations':1},
                         'B4':{'train_episodes':6,'iterations':3}},
        'requested_training_arms':['B2','B4'],'pilot_test_seeds':[800001],
        'core_evaluation_labels':['B0','B1','B2'],'statistics':{'pilot_n':1},'budget_gpu_hours':2.,
        'maximum_wall_seconds':7200.,'core_evaluation_reservation':{'episode_upper_seconds':1.}}
    def worker(label,stage,port,seed=None,red='finite',pool=None):
        calls.append((label,stage));dest=tmp_path/'runs'/label;dest.mkdir(parents=True,exist_ok=True)
        if stage=='train':
            (dest/'checkpoint.json').write_text(json.dumps({'history':[{}],'episodes_completed':2,
                'optimizer_status':'completed_unchanged','training_completed':True}))
        else:
            (dest/'summary.json').write_text(json.dumps({'status':'completed'}))
        return dest,{'status':'completed','summary_status':'completed'}
    monkeypatch.setattr('scripts.audit_training_cost.audit',lambda *a:None)
    run_training_study(protocol,tmp_path,Journal(),[{'port':8418}],worker,lambda:100,lambda _:None,threading.Event())
    assert calls==[('B2','train'),('B0','evaluate'),('B1','evaluate'),('B2','evaluate')]
    assert json.loads((tmp_path/'core_comparison.json').read_text())['status']=='completed'
    assert json.loads((tmp_path/'extension_status.json').read_text())['B4']['status']=='deferred_budget'


def test_each_required_update_is_profiled_and_frozen_after_its_own_batch(tmp_path,monkeypatch):
    import json, threading
    from research.progress import Journal, optimizer_batch_identity
    from scripts.run_campaign import run_training_study
    journal=Journal(tmp_path/'journal.sqlite3')
    protocol={'configs':{label:{'train_episodes':4,'iterations':2} for label in ('B2','B3')},
        'requested_training_arms':['B2','B3'],'all_arms_required':True,'pilot_test_seeds':[800001],
        'core_evaluation_labels':['B0','B1','B2'],'budget_gpu_hours':8.,'maximum_wall_seconds':28800.,
        'core_evaluation_reservation':{'episode_upper_seconds':10.}}
    committed={'B2':0,'B3':0};profiled=[]
    def worker(label,stage,port,seed=None,red='finite',pool=None):
        dest=tmp_path/'runs'/f'{label}-{stage}';dest.mkdir(parents=True,exist_ok=True)
        if stage=='evaluate':
            (dest/'summary.json').write_text(json.dumps({'status':'completed','seed':seed}))
            return dest,{'status':'completed','summary_status':'completed'}
        for iteration in range(committed[label]+1,3):
            pending={'trace_hash':f'{label}-{iteration}','resume_identity':{'iteration':iteration},
                'environment_episodes_completed':2*iteration}
            journal.checkpoint(f'pending_batch:{iteration}:{label}',pending)
            approval=journal.restore(f'preflight:{label}:{iteration}')
            if not approval:
                return dest,{'status':'incomplete','failure_status':'waiting_for_cost_preflight'}
            assert approval['batch_identity']==optimizer_batch_identity(pending)
            committed[label]=iteration
            (dest/'checkpoint.json').write_text(json.dumps({'history':[{}]*iteration,'episodes_completed':2*iteration,
                'optimizer_status':'completed_unchanged','training_completed':iteration==2}))
        return dest,{'status':'completed'}
    def profile(out,label,pending,port,*,iteration,deadline):
        profiled.append((label,iteration))
        return {'status':'measured','episode_upper_seconds':12.,'planned_parents':0,'planned_sg_chunks':0}
    monkeypatch.setattr('scripts.audit_training_cost.profile_optimizer',profile)
    monkeypatch.setattr('scripts.audit_training_cost.audit',lambda _:None)
    run_training_study(protocol,tmp_path,journal,[{'port':8418}],worker,lambda:28000,lambda _:None,threading.Event())
    assert profiled==[('B2',1),('B2',2),('B3',1),('B3',2)]
    state=journal.restore('campaign_cost_progress')
    assert state['updates']==committed=={'B2':2,'B3':2}
    assert set(state['evaluation_receipts'])=={'core','B3'}
    assert json.loads((tmp_path/'extension_status.json').read_text())['B3']['status']=='completed'


def test_curve_profiles_global_updates_and_reserves_only_segment_work(tmp_path,monkeypatch):
    import json,threading
    from research.progress import Journal,optimizer_batch_identity
    from scripts.run_campaign import run_training_study
    from scripts.audit_training_cost import campaign_reservation

    journal=Journal(tmp_path/'journal.sqlite3')
    protocol={'configs':{'B2':{'train_episodes':4,'iterations':2,'continuation':{'iteration':1}}},
        'checkpoint_evaluations':{f'B2@{k}':{} for k in (1,2,3)},
        'requested_training_arms':['B2'],'all_arms_required':True,'pilot_test_seeds':[81,82],
        'core_evaluation_labels':['B0','B1','B2'],'budget_gpu_hours':8.,'maximum_wall_seconds':28800.,
        'core_evaluation_reservation':{'episode_upper_seconds':10.}}
    first=campaign_reservation(protocol,1)
    assert first['counts']['optimizer_updates']==2 and first['counts']['training_episodes']==4
    assert first['counts']['frozen_test_episodes']==10
    committed=1;profiled=[];evaluated=[]

    def worker(label,stage,port,seed=None,red='finite',pool=None,*,checkpoint=None):
        nonlocal committed
        dest=tmp_path/'runs'/f'{label}-{stage}-{seed}';dest.mkdir(parents=True,exist_ok=True)
        if stage=='evaluate':
            if checkpoint:assert checkpoint['iteration']==int(label[3:])
            (dest/'summary.json').write_text(json.dumps({'status':'completed'}))
            evaluated.append((label,seed))
            return dest,{'status':'completed','summary_status':'completed','task_id':dest.name}
        for iteration in range(committed+1,4):
            pending={'trace_hash':str(iteration),'resume_identity':{'iteration':iteration},
                     'environment_episodes_completed':2*(iteration-1),'segment_completed_iterations':iteration-2}
            journal.checkpoint(f'pending_batch:{iteration}:B2',pending)
            reservation=journal.restore(f'preflight:B2:{iteration}')
            if not reservation:
                return dest,{'status':'incomplete','failure_status':'waiting_for_cost_preflight'}
            assert reservation['batch_identity']==optimizer_batch_identity(pending)
            committed=iteration
            (dest/'checkpoint.json').write_text(json.dumps({'history':[{}]*iteration,
                'segment_completed_iterations':iteration-1,'episodes_completed':2*(iteration-1),
                'optimizer_status':'completed_unchanged','training_completed':iteration==3}))
        return dest,{'status':'completed'}

    def profile(out,label,pending,port,*,iteration,deadline):
        profiled.append(iteration)
        return {'status':'measured','episode_upper_seconds':12.,'planned_parents':0,'planned_sg_chunks':0}

    bindings={f'B2@{k}':{'path':str(tmp_path/f'pool-{k}.json'),'iteration':k,
                          'checkpoint_sha256':str(k)*64,'pool_sha256':str(k)*64} for k in (1,2,3)}
    monkeypatch.setattr('scripts.run_campaign.bind_checkpoints',lambda *a:bindings)
    monkeypatch.setattr('scripts.audit_training_cost.profile_optimizer',profile)
    monkeypatch.setattr('scripts.audit_training_cost.audit',lambda _:None)
    run_training_study(protocol,tmp_path,journal,[{'port':8418}],worker,lambda:28000,lambda _:None,threading.Event())
    assert committed==3 and profiled==[2,3]
    assert evaluated==[(label,seed) for seed in (81,82) for label in ('B0','B1','B2@1','B2@2','B2@3')]
    assert journal.restore('campaign_cost_progress')['updates']=={'B2':2}
    assert journal.restore('preflight:B2:2')['counts']['optimizer_profiles']==1
    assert journal.restore('preflight:B2:3')['counts']['optimizer_profiles']==0
    receipts=journal.restore('campaign_cost_progress')['evaluation_receipts']['core']
    assert len(receipts)==10
    assert {value.get('checkpoint_iteration') for value in receipts.values()}=={None,1,2,3}
    progress=journal.restore('campaign_cost_progress')
    progress['evaluated_blocks']=[]
    progress['curve_evaluation_receipts'].pop('B2@3:finite:82')
    assert campaign_reservation(protocol,1,progress=progress)['counts']['frozen_test_episodes']==1


def test_campaign_cleanup_checks_process_identity_before_signaling(tmp_path):
    import subprocess,sys
    from scripts.run_campaign import process_identity,stop_owned
    import pytest
    worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
    try:
        entry=process_identity(worker.pid,wait_seconds=1)
        with pytest.raises(RuntimeError,match='ambiguous'):stop_owned({**entry,'start_ticks':'wrong'})
        assert worker.poll() is None
        assert stop_owned(entry)['status']=='stopped'
    finally:
        if worker.poll() is None:worker.terminate()
        worker.wait()


def test_resume_can_move_identical_policy_to_new_endpoints_without_changing_science():
    from research.config import validate,compatible_digest
    original=validate({'model':{'endpoint':'http://old','model':'Qwen/Qwen3-8B','revision':'fixture','temperature':1.,'max_tokens':192}})
    moved=deepcopy(original)
    moved['model'].update(endpoint='http://new',generation_endpoints=['http://new','http://second'],sg_workers=2)
    assert compatible_digest(original)==compatible_digest(moved)
    moved['model']['temperature']=.5
    assert compatible_digest(original)!=compatible_digest(moved)


def test_cost_forecast_separates_prefill_and_decode_instead_of_multiplying_both():
    from scripts.audit_training_cost import generation_cost_upper
    import pytest
    sample={'seconds':12.,'input_tokens':1000,'output_tokens':100,
        'timing':{'prefill_gpu_seconds':2.,'decode_gpu_seconds':9.}}
    # A doubled context: quadratic prefill, linear decode, one second overhead;
    # retain the registered 50% margin and full 768-token reservation.
    expected=(8+9/99*767*((2000+768)/(1000+100))+768/100)*1.5
    assert generation_cost_upper([sample],2000)==pytest.approx(expected)
    assert generation_cost_upper([{'seconds':2.,'input_tokens':100,'output_tokens':768}],200)==6.


def test_generation_forecast_uses_measured_long_context_instead_of_short_probe():
    from scripts.audit_training_cost import generation_cost_upper
    short={'seconds':2.,'input_tokens':100,'output_tokens':100,'timing':{'prefill_gpu_seconds':.5,'decode_gpu_seconds':1.}}
    long={'seconds':20.,'input_tokens':10000,'output_tokens':100,'timing':{'prefill_gpu_seconds':4.,'decode_gpu_seconds':15.}}
    assert generation_cost_upper([short,long],10000)==generation_cost_upper([long],10000)
    assert generation_cost_upper([short,long],10000)<generation_cost_upper([short],10000)


def test_selector_probe_uses_upstream_prompts_and_restores_live_rng_and_counter(offline):
    import random
    from research.skills import probe_selection
    from research.client import TextModel
    from research.progress import rng_snapshot
    pool=SecuritySkillPool(24);before=pool.snapshot();pool.add_skill(Skill('next','new initiation',['Remove'],'end'))
    rows=[{'seed':17,'agent':'blue_agent_4','step':2,'policy_invoked':True,
        'user_prompt':'actual selector state\n\n# EXECUTABLE ACTION CONTRACT\nactor only'}]
    model=TextModel(offline);model.counter=71;rng=rng_snapshot()
    result=probe_selection(before,pool.snapshot(),rows,offline,{'maximum_states':1,'epsilon':0.,'include_controls':True})
    assert rng_snapshot()==rng and model.counter==71 and result['paired_probe_n']==1
    for probes in result['probes'].values():
        prompt=probes[0]['model_calls'][0]['prompt']
        assert 'actual selector state' in prompt and 'actor only' not in prompt
        assert probes[0]['selector_source']=='llm'


def test_selector_probe_rejects_test_states_and_forbidden_seeds(offline):
    import pytest
    from research.skills import probe_selection
    p=SecuritySkillPool(24).snapshot();rows=[{'seed':17,'step':0,'policy_invoked':True,'user_prompt':'state'}]
    with pytest.raises(ValueError,match='Final-test'):probe_selection(p,p,rows,offline,data_role='frozen_test')
    with pytest.raises(ValueError,match='leaked'):probe_selection(p,p,rows,offline,{'forbidden_seeds':[17]})


def test_selection_shift_records_lost_skills_and_is_not_a_reward_rejection():
    from research.attribution import selection_shift
    old=[{'state_id':i,'sampling_seed':i,'choice':'RapidProcessResponse'} for i in range(4)]
    new=[{**r,'choice':'NetworkContainment_v2'} for r in old]
    r=selection_shift(old,new)
    assert r['disagreement_rate']==r['total_variation_distance']==1
    assert r['requires_rollout'] and not r['bad_policy_proven'] and not r['causal_reward_effect_estimated']
    assert r['previously_used_skills_absent']==['RapidProcessResponse']


def test_selection_distribution_separates_free_busy_starts_and_completions():
    from research.attribution import selection_distribution
    rows=[{'step':0,'agent':'a','policy':'llm','policy_invoked':True,'request_applied':True,
        'skill_id':'s','requested_action':'Remove h1','executed_actions':[{'name':'Remove'}],'action_status':'IN_PROGRESS'},
        {'step':1,'agent':'a','policy':'llm','policy_invoked':False,'requested_action':'Sleep',
         'executed_actions':[{'name':'Sleep'}],'action_status':'TRUE','behavior_outcome':{
         'completed_action':{'name':'Remove','target':'h1','started_at':0,'completed_at':2,'status':'TRUE'}}}]
    result=selection_distribution(rows,{'s':'family'})
    assert result['free_decisions']==1 and result['busy_automatic_wait_ticks']==1
    assert result['requested_free_actions']=={'Remove':1} and result['actual_free_action_starts']=={'Remove':1}
    assert result['observed_completed_calls']=={'Remove:TRUE':1} and result['family_decision_fractions']=={'family':1.}


def test_gpu_selection_excludes_foreign_compute_even_with_enough_memory(monkeypatch):
    from scripts.run_campaign import available_gpus
    from types import SimpleNamespace
    def run(command,**kwargs):
        return SimpleNamespace(stdout='0, GPU-a, 24000\n1, GPU-b, 24560\n' if 'index,uuid,memory.free' in command[1] else 'GPU-a, 99\n')
    monkeypatch.setattr('scripts.run_campaign.subprocess.run',run)
    eligible,all_rows=available_gpus(23000)
    assert [r['gpu'] for r in eligible]==[1] and all_rows[0]['compute_pids']==[99]


def test_live_selector_instrumentation_preserves_original_prompt_choice_and_rng(offline):
    import random
    from research.skills import SkillController
    pool=SecuritySkillPool(24);state={'user_prompt':'same observed state'}
    for seed in range(20):
        observed=[];direct=[]
        def audited_model(prompt,**kwargs):observed.append((prompt,kwargs));return '<choice>DeceptionDeployment</choice>'
        def original_model(prompt,**kwargs):direct.append((prompt,kwargs));return '<choice>DeceptionDeployment</choice>'
        controller=SkillController(pool,audited_model,{'epsilon':.1})
        random.seed(seed);actual=controller.choose(state,0);after=random.getstate()
        random.seed(seed);expected=pool.select_skill(state['user_prompt'],llm_agent=original_model,select_type='llm_model',epsilon=.1)
        assert (actual.name if actual else None)==(expected.name if expected else None)
        assert random.getstate()==after and observed==direct
        audit=controller.last_event['selection_audit']
        assert audit['source']==('llm' if direct else 'epsilon_exploration')


@pytest.mark.parametrize('final_shift',[False,True])
def test_ssv_final_probe_covers_whole_pool_after_multiple_parents_and_capacity(offline,monkeypatch,final_shift):
    from research.rollout import pool_digest
    pool=SecuritySkillPool(24);pool.max_size=len(pool.skills);before=deepcopy(pool.snapshot())
    parents=pool.skills[:2];exps=[];calls=[]
    for parent in parents:
        exp=experience();exp.skill=parent.name;exps.append(exp)
    def verify(old,new):
        calls.append((deepcopy(old),deepcopy(new)))
        return {'requires_rollout':final_shift and len(calls)==3}
    ev=Evolution(offline,{'schedule':'paper_batch','gate_mode':'paper_rtg','maintenance_mode':'paper_algorithm1',
        'best_of_n':1,'selection_shift_verification':True},selection_verifier=verify)
    monkeypatch.setattr(ev,'evolve',lambda p,e:(Skill(p.name+'_next',p.initiation,['Review status'],p.termination),'REFINE'))
    monkeypatch.setattr(ev,'probabilities',lambda p,es:[0.]*sum(len(e.transitions) for e in es))
    result=ev.update(pool,exps,{'test':0},1);final=result['final_selection_verification']
    assert len(calls)==3 and calls[-1][0]==before
    assert final['probed_pool_sha256']==pool_digest(calls[-1][1])
    assert len(calls[-1][1]['skills'])<=pool.max_size
    if final_shift:
        assert pool.snapshot()==before and not any(r['accepted'] for r in result['evolution'])
    else:assert final['committed_pool_sha256']==final['probed_pool_sha256']==pool_digest(pool.snapshot())


def test_scorer_profile_fills_missing_per_token_generation_cache_with_reference(tmp_path,monkeypatch):
    import json,sqlite3
    from contextlib import nullcontext
    from scripts.audit_training_cost import profile_fixed_update
    original=Skill('NetworkContainment','i',['Sleep'],'t')
    children=[Skill('candidate0','i',['Sleep'],'t'),Skill('candidate1','i',['Analyse'],'t')]
    exp=experience();exp.skill='NetworkContainment'
    source=tmp_path/'historical.sqlite3'
    with sqlite3.connect(source) as db:db.execute('CREATE TABLE tasks(id,kind,status,request,response)')
    class Client:
        identity={'model':'unit-test-fixture'};base_context={}
        def _fingerprint(self):return self.identity
        def _validate_scorer(self,identity):assert identity==self.identity
        def _request(self,route,body):
            assert route=='score'
            return {'identity':self.identity,'scores':[{'sum':-1.,'token_logprobs':[-1.],
                'tokens':1,'timing':{}} for row in body['samples']]}
    protocol={'fixed_update_source':{'journal':str(source)},'profile_full_sequence':True,
        'configs':{'B2':{'model':{'temperature':1.}},'B3':{}}}
    trained={'model_identity':Client.identity,'history':[{'evolution':[{'parent':'NetworkContainment',
        'old_skill':original.__dict__,'candidates':[{'skill':s.__dict__,'score':1.5} for s in children]}]}]}
    monkeypatch.setattr('scripts.audit_training_cost.render_sg',lambda *args:([],{}))
    result=profile_fixed_update(tmp_path,protocol,Client(),trained,{'experiences':[exp.__dict__]},
        {'ready':{'baselines':{'test':0},'pool':{}}},lambda:1000.)
    assert result['historical_exact_reference_samples']==0 and result['fresh_missing_per_token_reference_samples']==6
    assert result['reference_gate_reproduced'] and not result['backend_adopted']
    assert all(row['ppo_decisions_match'] for row in result['microbatches'].values())


def test_selector_contract_is_one_factor_and_upstream_maturity_filter_is_preserved(offline):
    from research.config import variant_config
    from research.skills import SkillController
    pool=SecuritySkillPool(24,seed_set='response_v1');state={'user_prompt':'visible','observation':{},'allowed_actions':[]}
    skill=pool.skills[0];calls=[]
    def model(prompt,*a,**k):calls.append(prompt);return '<choice>'+skill.name+'</choice>'
    for maturity,expected in ((2,skill.name),(3,None)):
        skill.maturity=maturity;skill.avg_gain=-.02
        controller=SkillController(pool,model,{'epsilon':0,'contract':'cage4_role_v1'})
        selected=controller.choose(state,0)
        assert (selected.name if selected else None)==expected
        assert 'CAGE4 defender selector contract' in calls[-1] and 'Return one JSON object' not in calls[-1]
        assert controller.last_event['selection_audit']['gain_filter_veto']==(maturity==3)
    assert variant_config('B1-selector-contract')['arm']=='E1'
    with pytest.raises(ValueError,match='retired'):variant_config('B3-selector-contract')
    assert variant_config('B1')['selector'].get('contract','upstream')=='upstream'


def test_static_selector_pilot_reserves_both_complete_episodes_before_launch(tmp_path,monkeypatch):
    from argparse import Namespace
    from scripts import run_campaign as campaign
    plan={'purpose':'development','train':[91000,91001],'validation':[],'final_test':[1234567],'transfer':[]}
    monkeypatch.setattr(campaign,'campaign_seed_plan',lambda args:(plan,{'exposed_seeds':[]}))
    monkeypatch.setattr(campaign,'campaign_budget',lambda args:(6.882450215,{'gpu_hours':6.882450215}))
    monkeypatch.setattr(campaign,'source_identity',lambda:{})
    monkeypatch.setattr(campaign,'core_cost_reservation',lambda seeds:{'episode_upper_seconds':1000})
    p=campaign.make_protocol(Namespace(frozen_policy_pilot=True,max_gpus=1,gpu_hours=1,wall_hours=1,minimum_free_mib=24000),tmp_path)
    assert p['core_evaluation_reservation']['episodes']==2
    assert p['core_evaluation_reservation']['gpu_seconds_estimate']==2390
    assert p['training_plan']=={'episodes':0,'iterations':0}
    left,right=(p['configs'][n] for n in p['required_evaluation_labels'])
    assert left['arm']==right['arm']=='E1' and left['pool']==right['pool']
    assert left['selector'].get('contract','upstream')=='upstream' and right['selector']['contract']=='cage4_role_v1'
    for key in ('model','steps','communication','action_contract','behavior_context'):assert left[key]==right[key]
    baseline=campaign.make_protocol(Namespace(frozen_policy_pilot=True,pilot_controller='B0',
        max_gpus=1,gpu_hours=1,wall_hours=1,minimum_free_mib=24000),tmp_path)
    assert baseline['required_evaluation_labels']==['B0','B1']
    assert baseline['core_evaluation_reservation']==p['core_evaluation_reservation']
    left,right=baseline['configs'].values()
    assert (left['arm'],right['arm'])==('E0','E1') and not left.get('pool') and right['pool']
    for key in ('model','steps','communication_encoder','action_contract','behavior_context','experiment_version'):
        assert left[key]==right[key]


def test_visible_cue_chain_keeps_selection_termination_busy_wait_and_completion_separate():
    from research.attribution import response_timeline
    common={'seed':1,'episode_id':0,'agent':'blue_agent_4','policy':'llm','observation_before':{},'observation_after':{}}
    rows=[{**common,'step':0,'policy_invoked':True,'request_applied':True,'requested_action':'Sleep','action_status':'UNKNOWN',
        'observation_after':{'h1':{'Processes':[{'PID':77}]}},'skill_id':'RiskBasedInvestigation',
        'skill_controller':{'selection_audit':{'selected':'RiskBasedInvestigation','source':'llm'}}},
      {**common,'step':1,'policy_invoked':False,'requested_action':'Sleep','action_status':'IN_PROGRESS'},
      {**common,'step':2,'policy_invoked':True,'request_applied':True,'requested_action':'Remove h1','action_status':'IN_PROGRESS','skill_id':'RapidProcessResponse',
        'skill_controller':{'selection_audit':{'selected':'RapidProcessResponse','source':'llm'},
            'events':[{'terminated':'RiskBasedInvestigation','reason':'model_termination'}]}},
      {**common,'step':3,'policy_invoked':False,'requested_action':'Sleep','action_status':'TRUE',
        'behavior_outcome':{'completed_action':{'name':'Remove','target':'h1','started_at':2,'completed_at':4,'status':'TRUE'}}}]
    event=response_timeline(rows)['events'][0];response=event['responses']['Remove']
    assert event['last_selection_before_cue']['selected']=='RiskBasedInvestigation'
    assert event['first_selection_after_cue']['step']==2 and event['first_termination_after_cue']['raw_status_not_recorded']
    assert response['busy_ticks_before_request']==1 and response['free_decisions_before_request']==0
    assert response['selection']['selected']=='RapidProcessResponse' and response['completion']['completed_at']==4


def test_urgent_cue_reselects_once_after_busy_without_forcing_a_primitive(offline):
    import json
    from research import ROOT
    from research.config import variant_config
    from research.skills import SkillController
    c=variant_config('B1-urgent-preemption');p=SecuritySkillPool(24,'response_v1');calls=[]
    p.restore(json.loads((ROOT/c['pool']).read_text())['pool'])
    assert c['selector']['urgent_preemption']
    with pytest.raises(ValueError,match='retired'):variant_config('B3-urgent-preemption')
    assert not variant_config('B1')['selector'].get('urgent_preemption')
    def model(prompt,**kwargs):
        calls.append(kwargs.get('purpose','selector'))
        return '<status>CONTINUE</status>' if 'purpose' in kwargs else '<choice>RiskBasedInvestigation</choice>'
    controller=SkillController(p,model,{**c['selector'],'epsilon':0})
    state={'user_prompt':'visible','observation':{'success':'UNKNOWN'},'hosts':['h1'],'behavior_context':{'open_cases':[]}}
    assert controller.choose(state,0).name=='RiskBasedInvestigation'
    case={'host':'h1','observed_level':3,'file_indicators':['escalate.sh'],'evidence_version':1,'evidence_age':0}
    state['behavior_context']['open_cases']=[case];state['observation']['success']='IN_PROGRESS'
    controller.choose(state,1);assert calls==['selector','termination']
    state['observation']['success']='UNKNOWN';controller.choose(state,2)
    assert calls[-1]=='selector' and controller.last_event['events'][0]['reason']=='new_observable_urgent_case'
    # Reselection is still the upstream selector. It chose the same skill.
    assert controller.active.name=='RiskBasedInvestigation'
    controller.choose(state,3);assert calls[-1]=='termination'
    case['evidence_version']=2;controller.choose(state,4);assert calls[-1]=='selector'


def test_opportunity_denominators_require_recorded_host_access_and_link_own_completion():
    from research.attribution import response_opportunity_audit
    case={'host':'h1','observed_level':1,'flagged_pids':['7'],'response_due':True,
          'evidence_version':1,'evidence_age':0}
    row={'policy':'llm','agent':'blue_agent_4','seed':1,'episode_id':0,
         'policy_invoked':True,'request_applied':True,'requested_action':'Sleep',
         'behavior_context':{'open_cases':[case]},'assigned_hosts':['h1'],'step':0}
    busy={**row,'step':1,'policy_invoked':False,'request_applied':False}
    request={**row,'step':2,'skill_id':'RapidProcessResponse','requested_action':'Remove h1'}
    completion={**busy,'step':3,'behavior_outcome':{'completed_action':{
        'name':'Remove','target':'h1','started_at':2,'completed_at':4,'status':'TRUE'}}}
    unsupported={**row,'step':4,'assigned_hosts':['h2']}
    report=response_opportunity_audit([row,busy,request,completion,unsupported]);counts=report['counts']
    assert counts['open_case_free_decisions']==3 and counts['urgent_free_opportunities']==2
    assert counts['addressable_case_requests']==counts['linked_completed_calls']==1
    assert report['median_first_request_delay_free_decisions']==1
    assert report['observable_resolution_rate'] is None
